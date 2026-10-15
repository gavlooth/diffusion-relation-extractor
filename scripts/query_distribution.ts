#!/usr/bin/env bun
// Compare exact training histograms without opening validation or test data.
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';

const [input, output, finalOutput] = process.argv.slice(2);
if (!input || !output) throw new Error('usage: bun scripts/query_distribution.ts INPUT.json COMPARISON.json [ENRICHED_REPORT.json]');
const report = JSON.parse(await readFile(input, 'utf8'));
if (report.split !== 'train') throw new Error('only a training distribution may define the query rule');
type Bin = { tokens: number; targets: number; positive_targets: number; documents: number };
type Rule = { numerator: number; denominator: number };
const bins: Bin[] = report.exact_joint_distribution.filter((b: Bin) => b.tokens > 0 && b.tokens <= report.max_tokens);
const total = bins.reduce((n, b) => n + b.documents, 0);
const rank = Number((BigInt(total) * 999n + 999n) / 1000n);
function compare(a: Rule, b: Rule): number {
  const left = BigInt(a.numerator) * BigInt(b.denominator);
  const right = BigInt(b.numerator) * BigInt(a.denominator);
  return left < right ? -1 : left > right ? 1 : 0;
}
function reduce(rule: Rule): Rule {
  let a = rule.numerator, b = rule.denominator;
  while (b) [a, b] = [b, a % b];
  return { numerator: rule.numerator / a, denominator: rule.denominator / a };
}
function count(tokens: number, rule: Rule): number {
  return Math.max(64, Number((BigInt(tokens) * BigInt(rule.numerator) + BigInt(rule.denominator) - 1n) / BigInt(rule.denominator)));
}
function summarize(rule: Rule) {
  let covered = 0, queries = 0n, tokenQueries = 0n, omitted = 0n;
  for (const b of bins) {
    const q = count(b.tokens, rule);
    if (q >= b.targets) covered += b.documents;
    omitted += BigInt(Math.max(0, b.targets - q)) * BigInt(b.documents);
    queries += BigInt(q) * BigInt(b.documents);
    tokenQueries += BigInt(q) * BigInt(b.tokens) * BigInt(b.documents);
  }
  return { ...reduce(rule), expression: 'max(64, ceil(tokens * numerator / denominator))', floor: 64,
    eligible_documents: total, covered_documents: covered, coverage: covered / total,
    exceeding_documents: total - covered, targets_without_loss: omitted.toString(),
    counts: Object.fromEntries([512, 2048, 4096].map(t => [t, count(t, rule)])),
    mean_queries: Number(queries) / total, total_query_tokens: tokenQueries.toString(),
    four_pointer_head_query_tokens_per_round: (4n * tokenQueries).toString() };
}
const densities = bins.map(b => ({ numerator: b.targets <= 64 ? 0 : b.targets, denominator: b.tokens, documents: b.documents }));
densities.sort(compare);
let seen = 0;
let floorAwareRule: Rule | undefined;
for (const row of densities) {
  seen += row.documents;
  if (seen >= rank) { floorAwareRule = row; break; }
}
if (!floorAwareRule) throw new Error('no eligible training rows');
if (floorAwareRule.numerator === 0) {
  floorAwareRule = densities.find(d => d.numerator > 0) ?? report.formula;
}
const raw = summarize(report.formula);
const floorAware = summarize(floorAwareRule);
if (BigInt(raw.covered_documents) * 1000n < BigInt(total) * 999n) throw new Error('production rule fails99.9% coverage');
if (report.exceedances.length !== raw.exceeding_documents ||
    report.exceedances.reduce((n: bigint, d: { targets_without_loss: number }) => n + BigInt(d.targets_without_loss), 0n).toString() !== raw.targets_without_loss) {
  throw new Error('exact production-rule exceedance inventory differs from the joint distribution');
}
const decision = 'Production retains the direct nearest-rank empirical99.9 target/token-density percentile with floor64. The floor-aware minimum-positive-density alternative was explicitly rejected because it remains64 through3092 tokens and discards substantially more training targets despite global document coverage.';
const scriptSha256 = createHash('sha256').update(await readFile(import.meta.filename)).digest('hex');
const summary = { split: 'train', input, decision, selected: raw, raw_density: raw, rejected_floor_aware: floorAware,
  rejected_alternative_query_token_reduction_fraction: 1 - Number(floorAware.total_query_tokens) / Number(raw.total_query_tokens),
  comparison_script_sha256: scriptSha256 };
if (finalOutput) {
  const positives = new Map<string, { tokens: number; positive_targets: number; documents: number }>();
  const allTargets = new Map<string, { tokens: number; targets: number; documents: number }>();
  for (const b of report.exact_joint_distribution as Bin[]) {
    const positiveKey = `${b.tokens}:${b.positive_targets}`;
    const targetKey = `${b.tokens}:${b.targets}`;
    const positive = positives.get(positiveKey) ?? { tokens: b.tokens, positive_targets: b.positive_targets, documents: 0 };
    const target = allTargets.get(targetKey) ?? { tokens: b.tokens, targets: b.targets, documents: 0 };
    positive.documents += b.documents;
    target.documents += b.documents;
    positives.set(positiveKey, positive);
    allTargets.set(targetKey, target);
  }
  const finalReport = { ...report, formula: { ...report.formula, ...raw }, decision,
    formula_candidates: { raw_density: raw, rejected_floor_aware: floorAware },
    positive_only_distribution: [...positives.values()].sort((a, b) => a.tokens - b.tokens || a.positive_targets - b.positive_targets),
    target_distribution: [...allTargets.values()].sort((a, b) => a.tokens - b.tokens || a.targets - b.targets),
    comparison_script_sha256: scriptSha256 };
  await writeFile(finalOutput, JSON.stringify(finalReport, null, 2) + '\n');
}
await writeFile(output, JSON.stringify(summary, null, 2) + '\n');
console.log(JSON.stringify(summary, null, 2));
