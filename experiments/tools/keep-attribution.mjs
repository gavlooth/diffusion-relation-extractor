// Print the saved H168 keep-network attribution tables.
//   bun experiments/tools/keep-attribution.mjs table OUT.json
// The historical measurement used keep_fit attribute at 78e1624; this reader does not launch a trainer.
// Saved results preserve whole-trajectory input shuffles, exact Shapley shares and recurrent-state resets.
import { readFileSync } from "node:fs";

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
if (mode === "table") {
  console.log(tables(JSON.parse(readFileSync(rest[0], "utf8"))));
} else if (mode !== undefined) {
  console.error("usage: keep-attribution.mjs table OUT");
  process.exit(2);
}
