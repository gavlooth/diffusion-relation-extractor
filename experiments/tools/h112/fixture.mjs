#!/usr/bin/env bun
// H112 tests[0], H108 (a2) check 1: writes the grid and the verified reference's values that the Rust test
// level_conditioned_baseline_equals_the_reference (rust/crates/dre-relations/src/slot_born.rs) compares against.
// The reference is experiments/tools/h108/reference.mjs (tests[0] (a1) of H108 passed 7/7): (k, q) read from the
// H070 total-count masses (nbFromMasses), the log weights by levelPosteriorLogits and the mass beyond capacity by
// levelMassBeyondCapacity. Grid: every source's prior at two byte lengths; levels 0, 0.001, 0.03, 0.5, 1; real n
// (0 and three non-integers); capacities 0, 1, 5, 64. -Infinity is written as null.
// usage: bun experiments/tools/h112/fixture.mjs > experiments/tools/h112/baseline-fixture.json
import { h070TotalCountLogMasses, levelMassBeyondCapacity, levelPosteriorLogits, nbFromMasses } from '../h108/reference.mjs';

export function cases() {
  const out = [];
  for (const [source, language] of [['redfm', 'en'], ['sredfm', 'de'], ['redocred', 'en'], ['klue', 'ko'], ['webred', 'en']])
    for (const bytes of [400, 6000]) {
      const nb = nbFromMasses(h070TotalCountLogMasses(source, language, bytes, 8));
      for (const t of [0, 0.001, 0.03, 0.5, 1])
        for (const n of [0, 0.37, 7.9, 41.86])
          for (const remaining of [0, 1, 5, 64]) {
            const logits = levelPosteriorLogits(nb, n, t, remaining).map(x => Number.isFinite(x) ? x : null);
            out.push({ source, language, bytes, t, n, remaining, logits, beyond: levelMassBeyondCapacity(nb, n, t, remaining) });
          }
    }
  return out;
}

if (import.meta.main) console.log(JSON.stringify({ reference: 'experiments/tools/h108/reference.mjs', cases: cases() }));
