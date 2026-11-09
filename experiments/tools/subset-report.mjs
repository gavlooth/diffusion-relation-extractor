import { writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";

const fields = ["source", "language", "id", "record_sha256"];
function key(row, hash = true) {
  const names = hash ? fields : fields.slice(0, 3);
  if (names.some((name) => typeof row?.[name] !== "string" || !row[name])) throw new Error(`Document requires ${names.join("/")}`);
  return JSON.stringify(names.map((name) => row[name]));
}
function counts(rows, hash = true) {
  const result = new Map();
  for (const row of rows) { const id = key(row, hash); result.set(id, (result.get(id) ?? 0) + 1); }
  return result;
}
function select(rows, wanted, hash = true) {
  const remaining = new Map(wanted);
  const selected = rows.filter((row) => {
    const id = key(row, hash), n = remaining.get(id) ?? 0;
    if (!n) return false;
    remaining.set(id, n - 1); return true;
  });
  if ([...remaining.values()].some((n) => n !== 0)) throw new Error("Source report lacks the exact requested document multiset");
  return selected;
}
function checkInventory(report) {
  const records = report?.cohort?.records, documents = report?.modes?.proposed_entities?.documents;
  if (!Array.isArray(records) || !Array.isArray(documents) || !records.length || !report.cohort.sha256) throw new Error("Report requires a nonempty cohort and proposed document inventory");
  const inventory = counts(records);
  if (records.length !== documents.length || select(documents, inventory).length !== documents.length) throw new Error("Report cohort and evaluated document multisets differ");
  return { records, documents };
}

/// Select identities only, never counts/outcomes. No document is synthesized or
/// repeated to fill a missing exposure; aggregate metrics are deliberately absent.
export function subsetReport(source, reference) {
  const original = checkInventory(source), target = checkInventory(reference);
  select(original.records, counts(target.records));
  const documents = select(original.documents, counts(target.records));
  const mode = { documents };
  const stages = source.modes.proposed_entities.loss_stages?.documents;
  if (Array.isArray(stages)) {
    const hashes = new Map();
    for (const row of original.documents) { const id = key(row, false); if (!hashes.has(id)) hashes.set(id, new Set()); hashes.get(id).add(row.record_sha256); }
    if (stages.some((row) => row.record_sha256 === undefined && hashes.get(key(row, false))?.size !== 1)) throw new Error("Ambiguous hash-free loss-stage identity");
    const resolved = stages.map((row) => row.record_sha256 === undefined ? { ...row, record_sha256: [...hashes.get(key(row, false))][0] } : row);
    mode.loss_stages = { documents: select(resolved, counts(target.records)) };
  }
  return { ...source, cohort: structuredClone(reference.cohort), modes: { proposed_entities: mode } };
}

if (import.meta.main) {
  try {
    if (Bun.argv.length !== 5) throw new Error("Usage: bun experiments/tools/subset-report.mjs SOURCE_REPORT REFERENCE_REPORT NEW_OUTPUT");
    const [source, reference] = await Promise.all(Bun.argv.slice(2, 4).map((path) => Bun.file(path).text()));
    const report = subsetReport(JSON.parse(source), JSON.parse(reference));
    const hash = (text) => createHash("sha256").update(text).digest("hex");
    await writeFile(Bun.argv[4], `${JSON.stringify(report, null, 2)}\n`, { flag: "wx" });
    await writeFile(`${Bun.argv[4]}.provenance.json`, `${JSON.stringify({ source: Bun.argv[2], source_sha256: hash(source), reference: Bun.argv[3], reference_sha256: hash(reference), cohort_sha256: report.cohort.sha256, selection: "exact identity multiset; first source exposure on ties; no metric-based selection" }, null, 2)}\n`, { flag: "wx" });
    console.log(JSON.stringify({ output: Bun.argv[4], documents: report.cohort.records.length, cohort_sha256: report.cohort.sha256 }));
  } catch (error) { console.error(error.message); process.exitCode = 1; }
}
