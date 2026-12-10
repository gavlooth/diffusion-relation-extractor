// H168: attribution of the fitted keep network (AGENTS.md, 2026-12-09: attribution, not retraining).
//   bun experiments/tools/keep-attribution.mjs run GPU_WRAPPER KEEP_FIT_BINARY OUT.json <keep_fit attribute arguments...>
//     runs `keep_fit attribute ... --out OUT.json` under the GPU wrapper (the locks) and prints the tables;
//   bun experiments/tools/keep-attribution.mjs table OUT.json
//     prints the tables of a finished run.
// The measurement itself is `keep_fit attribute` (rust/src/train/keep_attribution.rs): the stopping documents' own
// trajectories under the fitted network, replayed with one input group shuffled across whole trajectories,
// exact Shapley shares over the groups with the shuffled background, and the recurrent state reset.
import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";

const pct = (x) => (x === null || x === undefined ? "n/a" : `${(100 * x).toFixed(1)}%`);
const num = (x, digits = 4) => (x === null || x === undefined ? "n/a" : x.toFixed(digits));

export function tables(result) {
  const lines = [];
  const base = result.baseline;
  lines.push(`Documents ${result.documents}, trajectories ${result.trajectories}, slot reads ${result.slot_reads}, labelled fields ${result.labelled_fields}; ` +
    `baseline loss ${num(base.loss)}, kept ${base.kept_fields} of ${base.labelled_fields}, share right of kept ${pct(base.share_right_of_kept)}; ` +
    `${result.background_draws} shuffles of the trajectories per coalition.`);
  lines.push("", "One group shuffled across whole trajectories", "",
    "| group | loss | change | share right of kept | change | decisions changed |", "|---|---|---|---|---|---|");
  for (const [group, row] of Object.entries(result.one_group_shuffled)) {
    lines.push(`| ${group} | ${num(row.loss)} | ${num(row.loss_change)} | ${pct(row.share_right_of_kept)} | ${num(100 * row.share_change, 1)} pt | ${pct(row.decisions_changed)} |`);
  }
  lines.push("", "Exact Shapley credit (shuffled background)", "",
    "| group | loss credit | share of loss gain | share-right credit | share of share-right gain |", "|---|---|---|---|---|");
  for (const [group, row] of Object.entries(result.shapley)) {
    lines.push(`| ${group} | ${num(row.loss_credit)} | ${pct(row.loss_share)} | ${num(row.share_right_credit)} | ${pct(row.share_right_share)} |`);
  }
  lines.push("", "Recurrent state reset to the initial vector (call numbers from zero), later calls replayed", "",
    "| call | trajectories | loss | after reset | share right | after reset | kept | after reset | decisions changed |", "|---|---|---|---|---|---|---|---|---|");
  for (const [call, row] of Object.entries(result.reset_recurrent_state)) {
    if (!row.trajectories) { lines.push(`| ${call} | 0 | | | | | | | |`); continue; }
    lines.push(`| ${call} | ${row.trajectories} | ${num(row.loss)} | ${num(row.loss_after_reset)} | ${pct(row.share_right_of_kept)} | ${pct(row.share_right_after_reset)} | ${row.kept_fields} | ${row.kept_fields_after_reset} | ${pct(row.decisions_changed)} |`);
  }
  return lines.join("\n");
}

const [mode, ...rest] = process.argv.slice(2);
if (mode === "run") {
  const [wrapper, binary, out, ...args] = rest;
  const done = spawnSync(wrapper, [binary, "attribute", ...args, "--out", out], { stdio: "inherit" });
  if (done.status !== 0) process.exit(done.status ?? 1);
  console.log(tables(JSON.parse(readFileSync(out, "utf8"))));
} else if (mode === "table") {
  console.log(tables(JSON.parse(readFileSync(rest[0], "utf8"))));
} else if (mode !== undefined) {
  console.error("usage: keep-attribution.mjs run WRAPPER BINARY OUT args... | table OUT");
  process.exit(2);
}
