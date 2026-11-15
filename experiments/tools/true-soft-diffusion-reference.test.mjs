import test from 'node:test';
import assert from 'node:assert/strict';
import { writeFile, readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { CHECK_PLAN, REQUIRED_CHECKS, runChecks } from './true-soft-diffusion-reference.mjs';

// The exact trace support and additional source ceiling are pinned in CHECK_PLAN.
// This test is run only after the H033 preregistration and independent review.
// Exclusive creation preserves the first numerical artifact, including failures.
test('H033 centered-simplex Gaussian reference checks', { timeout: 600000 }, async () => {
  const text = process.env.H033_ACTUAL_MAX_SUPPORT;
  assert.equal(text, String(CHECK_PLAN.actualMaxSupport), 'Set H033_ACTUAL_MAX_SUPPORT=638, the registered exact trace maximum');
  const actualMaxSupport = Number(text);
  const started = performance.now();
  const results = runChecks({ actualMaxSupport });
  results.elapsedSeconds = (performance.now() - started) / 1000;
  results.provenance = {};
  for (const name of ['true-soft-diffusion-reference.mjs', 'true-soft-diffusion-reference.test.mjs']) {
    const bytes = await readFile(new URL(name, import.meta.url));
    results.provenance[name] = createHash('sha256').update(bytes).digest('hex');
  }
  const artifact = new URL('../results/H033-reference-checks.json', import.meta.url);
  const serialized = `${JSON.stringify(results, null, 2)}\n`;
  await writeFile(artifact, serialized, { flag: 'wx' });

  for (const record of results.schedules.records) {
    console.log(`H033 schedule K=${record.K} n=${record.n} maxResidual=${Math.max(...record.rows.map(row => row.residual)).toExponential(6)} pass=${record.pass}`);
  }
  for (const record of results.jointPosterior.records) {
    console.log(`H033 joint K=${record.K} ${record.label} counts=${record.multinomial.counts.join(',')} maxSE=${record.multinomial.maximumStandardErrors.toFixed(6)} agreementSE=${record.agreement.maximumStandardErrors.toFixed(6)} pass=${record.pass}`);
  }
  for (const record of results.objective.records) {
    console.log(`H033 objective K=${record.K} NLL=${record.exactGenerativeNegativeLogProbability.toFixed(9)} negativeELBO=${record.negativeELBO.toFixed(9)} diagnosticSumU=${record.diagnosticUpper.toFixed(9)} trainingSumCE=${record.trainingCompleteCESum.toFixed(9)} quadratureDifference=${record.summedQuadratureDifference.toExponential(6)} pass=${record.pass}`);
  }
  for (const record of results.partialObservation.records) {
    console.log(`H033 partial K=${record.K} eventNLL=${record.observedNegativeLogProbability.toFixed(9)} completionELBO=${record.variationalELBO.toFixed(9)} diagnosticCompletionU=${record.diagnosticVariationalUpper.toFixed(9)} trainingCompletionCE=${record.trainingCompleteCEBound.toFixed(9)} naiveCE=${record.naiveObservedEventCE.toFixed(9)} bridgeKL=${record.trueCompleteBridgeKL.toFixed(9)} pass=${record.pass}`);
  }
  console.log(`H033 Bayes identities=${results.reverseBayesIdentity.records.length} maxLogError=${results.reverseBayesIdentity.maximumLogError.toExponential(6)} pass=${results.reverseBayesIdentity.pass}`);
  console.log(`H033 proper-score pi=${results.properScoring.pi} analyticUOptimum=${results.properScoring.analyticUOptimum.toFixed(9)} pass=${results.properScoring.pass}`);
  console.log(`H033 summary comparisons=${results.statistics.scalarComparisons} simultaneousNormalApproximation=${results.statistics.normalApproximationUnionBound.toExponential(6)} draws=${results.randomUniformDraws} pass=${results.pass}`);
  assert.deepEqual(REQUIRED_CHECKS.filter(key => results[key]?.pass !== true), [], `Failed required checks; see ${artifact.pathname}`);
  assert.equal(results.pass, true);
});
