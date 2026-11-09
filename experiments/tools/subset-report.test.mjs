import { expect, test } from "bun:test";
import { subsetReport } from "./subset-report.mjs";

const row = (id, tp = 1, hash = `hash-${id}`) => ({ source: "redfm", language: "en", id, record_sha256: hash, counts: { tp } });
function report(documents, sha256 = "full") {
  return { evaluator_sha256: "original-evaluator", model_sha256: "original-model", cohort: { sha256, records: documents.map(({ counts, ...identity }) => identity) }, modes: { proposed_entities: { overall: { stale: true }, documents, loss_stages: { overall: { stale: true }, documents: documents.map(({ source, language, id }) => ({ source, language, id, stages: { gold: 2 } })) } } } };
}
test("projects the exact cohort multiset, preserves original outputs and drops stale aggregates", () => {
  const source = report([row("a", 2), row("b", 7), row("a", 3), row("c", 9)]);
  const reference = report([row("a"), row("a"), row("c")], "native-54");
  const result = subsetReport(source, reference);
  expect(result.cohort).toEqual(reference.cohort);
  expect(result.evaluator_sha256).toBe("original-evaluator");
  expect(result.modes.proposed_entities.documents.map(({ counts }) => counts.tp)).toEqual([2, 3, 9]);
  expect(result.modes.proposed_entities.overall).toBeUndefined();
  expect(result.modes.proposed_entities.loss_stages.overall).toBeUndefined();
  expect(result.modes.proposed_entities.loss_stages.documents.map(({ record_sha256 }) => record_sha256)).toEqual(["hash-a", "hash-a", "hash-c"]);
  expect(source.modes.proposed_entities.overall).toEqual({ stale: true });
});
test("does not invent a repeated exposure or substitute a different record hash", () => {
  const source = report([row("a")]);
  expect(() => subsetReport(source, report([row("a"), row("a")]))).toThrow("exact requested document multiset");
  expect(() => subsetReport(source, report([row("a", 1, "different")]))).toThrow("exact requested document multiset");
});
test("rejects incoherent source and reference inventories", () => {
  const source = report([row("a")]);
  const reference = report([row("a")]);
  source.modes.proposed_entities.documents = [row("b")];
  expect(() => subsetReport(source, reference)).toThrow("exact requested document multiset");
  expect(() => subsetReport(reference, report([]))).toThrow("nonempty cohort");
});
test("rejects ambiguous hash-free stage rows and accepts explicit hashes", () => {
  const source = report([row("a"), row("a", 1, "second")]);
  const reference = report([row("a")]);
  expect(() => subsetReport(source, reference)).toThrow("Ambiguous");
  source.modes.proposed_entities.loss_stages.documents.forEach((stage, i) => stage.record_sha256 = source.cohort.records[i].record_sha256);
  expect(subsetReport(source, reference).modes.proposed_entities.loss_stages.documents).toHaveLength(1);
});
test("rejects a missing loss-stage exposure rather than silently dropping it", () => {
  const source = report([row("a"), row("b")]);
  source.modes.proposed_entities.loss_stages.documents.pop();
  expect(() => subsetReport(source, report([row("b")]))).toThrow("exact requested document multiset");
});
