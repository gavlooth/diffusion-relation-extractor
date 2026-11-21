#!/usr/bin/env bun
// The constrained selection's component sizes that validation documents need (`extract::selection`):
// facts sharing an entity form one component in provided mode; in proposed mode every fact of a
// document is one component (unobserved aliases can join any endpoints). Exact enumeration of a
// component of n facts costs 2^n assignments. Prints, per validation file and over all, the largest
// component of each mode and its quantiles.
//
// Usage: bun experiments/tools/constraint-component-sizes.mjs <prepared root>
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

const root = process.argv[2];
if (!root) throw new Error("usage: constraint-component-sizes.mjs <prepared root>");
const files = [];
const walk = (directory) => {
  for (const name of readdirSync(directory)) {
    const path = join(directory, name);
    if (statSync(path).isDirectory()) walk(path);
    else if (name === "validation.jsonl") files.push(path);
  }
};
walk(root);

/** Largest group of distinct facts joined by shared entities (union–find over entity ids). */
function providedComponent(relations) {
  const parent = new Map();
  const find = (x) => { while (parent.get(x) !== x) { parent.set(x, parent.get(parent.get(x))); x = parent.get(x); } return x; };
  const add = (x) => { if (!parent.has(x)) parent.set(x, x); };
  for (const { subject, object } of relations) { add(subject); add(object); parent.set(find(subject), find(object)); }
  const sizes = new Map();
  for (const { subject } of relations) sizes.set(find(subject), (sizes.get(find(subject)) ?? 0) + 1);
  return Math.max(0, ...sizes.values());
}

const quantile = (sorted, q) => sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] : 0;
const summary = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  return { documents: sorted.length, max: sorted.at(-1) ?? 0, p50: quantile(sorted, 0.5), p90: quantile(sorted, 0.9), p99: quantile(sorted, 0.99),
    over_10: sorted.filter((n) => n > 10).length };
};
const all = { proposed: [], provided: [] };
for (const file of files.sort()) {
  const proposed = []; const provided = [];
  for (const line of readFileSync(file, "utf8").split("\n")) {
    if (!line.trim()) continue;
    const record = JSON.parse(line);
    const facts = [...new Map((record.relations ?? []).map((r) => [`${r.subject}|${r.label}|${r.object}`, r])).values()];
    proposed.push(facts.length); provided.push(providedComponent(facts));
  }
  all.proposed.push(...proposed); all.provided.push(...provided);
  console.log(JSON.stringify({ file: file.slice(root.length + 1), proposed: summary(proposed), provided: summary(provided) }));
}
console.log(JSON.stringify({ file: "all", proposed: summary(all.proposed), provided: summary(all.provided) }));
