#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile, mkdir, link, unlink, writeFile, realpath, stat, open } from 'node:fs/promises';
import path from 'node:path';

const MODEL_SHA256 = 'fc664f0d14657ee41c2df6f78d8942ec170fea33a447f84ec1644f62576eedd9';
const encoder = new TextDecoder('utf-8', { fatal: true });
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const stable = value => JSON.stringify(value);
const fail = message => { throw new Error(message); };
function options(args) {
  const result = {};
  while (args.length) {
    const key = args.shift();
    if (!key.startsWith('--') || args.length === 0) fail(`expected option and value, got ${key}`);
    if (Object.hasOwn(result, key)) fail(`duplicate option ${key}`);
    result[key] = args.shift();
  }
  return result;
}
function required(opts, key) { if (!opts[key]) fail(`${key} is required`); return opts[key]; }
function rawText(rawUtf8) { return typeof rawUtf8 === 'string' ? rawUtf8 : encoder.decode(rawUtf8); }
function normalRecord(rawUtf8) { return JSON.parse(rawText(rawUtf8).replace(/\r$/, '')); }
function parseRawRecord(rawUtf8) {
  if (typeof JSON.rawJSON !== 'function') fail('runtime lacks JSON.rawJSON required for Rust-canonical record hashing');
  return JSON.parse(rawText(rawUtf8).replace(/\r$/, ''), (key, value, context) =>
    typeof value === 'number' ? JSON.rawJSON(context.source) : value);
}
function sortedValue(value) {
  if (Array.isArray(value)) return value.map(sortedValue);
  if (value && typeof value === 'object' && !Object.hasOwn(value, 'rawJSON'))
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, sortedValue(value[key])]));
  return value;
}
function canonicalRecord(record) {
  const span = item => {
    const value = { start: item.start, end: item.end, text: item.text };
    if (item.annotation_surfaceform !== null && item.annotation_surfaceform !== undefined) value.annotation_surfaceform = item.annotation_surfaceform;
    return value;
  };
  return {
    id: record.id, text: record.text,
    entities: record.entities.map(entity => ({ id: entity.id, mentions: entity.mentions.map(span), entity_type: entity.entity_type, source_id: entity.source_id })),
    relations: record.relations.map(relation => ({ subject: relation.subject, object: relation.object, label: relation.label,
      evidence: relation.evidence.map(span), evidence_granularity: relation.evidence_granularity, metadata: sortedValue(relation.metadata) })),
    language: record.language, source: record.source, split: record.split, licence: record.licence,
    annotation_quality: record.annotation_quality, text_origin: record.text_origin, source_id: record.source_id,
    source_title: record.source_title, converter_version: record.converter_version,
  };
}
export function recordHash(rawUtf8) {
  return sha256(Buffer.from(stable(canonicalRecord(parseRawRecord(rawUtf8)))));
}
export function assertionId(recordSha256, subject, predicate, object) {
  return sha256(Buffer.from(stable({ record_sha256: recordSha256,
    subject_span: [subject.start_byte, subject.end_byte], predicate_id: predicate,
    object_span: [object.start_byte, object.end_byte] })));
}
async function atomic(pathname, bytes) {
  await mkdir(path.dirname(pathname), { recursive: true });
  const temporary = `${pathname}.${process.pid}.part`;
  try {
    await writeFile(temporary, bytes, { flag: 'wx' });
    await link(temporary, pathname);
  } finally {
    await unlink(temporary).catch(error => { if (error.code !== 'ENOENT') throw error; });
  }
}
async function hashFile(filename) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(filename)) hash.update(chunk);
  return hash.digest('hex');
}
export async function readFullRecordAfterByte(file, offset, fileSize) {
  if (!Number.isSafeInteger(offset) || offset < 0 || offset >= fileSize) return null;
  const buffer = Buffer.allocUnsafe(64 * 1024);
  const parts = [];
  let position = offset, skipFragment = offset !== 0, recordStart = offset;
  while (position < fileSize) {
    const { bytesRead } = await file.read(buffer, 0, Math.min(buffer.length, fileSize - position), position);
    if (!bytesRead) break;
    let cursor = 0;
    if (skipFragment) {
      const end = buffer.indexOf(0x0a, 0);
      if (end < 0 || end >= bytesRead) { position += bytesRead; continue; }
      cursor = end + 1; recordStart = position + cursor; skipFragment = false;
    }
    const end = buffer.indexOf(0x0a, cursor);
    if (end >= cursor && end < bytesRead) {
      parts.push(Buffer.from(buffer.subarray(cursor, end)));
      return { raw: Buffer.concat(parts), record_start_byte: recordStart };
    }
    parts.push(Buffer.from(buffer.subarray(cursor, bytesRead)));
    position += bytesRead;
  }
  return !skipFragment && parts.some(part => part.length)
    ? { raw: Buffer.concat(parts), record_start_byte: recordStart } : null;
}
function checkPreparedManifest(manifest) {
  if (manifest.converter_version !== 'relations-1' || manifest.heldout_only !== false) fail('conversion manifest is not the full prepared corpus');
  const decontamination = manifest.decontamination;
  const expectedKeys = ['QID', 'language/page_id', 'URL', 'language/title'];
  const expectedMinhash = { shingle_unit: 'Unicode scalar', shingle_size: 13, sample_size: 128,
    estimator: 'bottom-k union Jaccard', threshold: 0.8 };
  if (decontamination?.exact_text !== 'NFC' || stable(decontamination.source_family_keys) !== stable(expectedKeys)
      || stable(decontamination.minhash) !== stable(expectedMinhash)) fail('conversion manifest lacks the required decontamination identity');
  if (!decontamination.family_links?.local_path || !decontamination.family_links.sha256) fail('conversion manifest lacks its family-link snapshot identity');
}
async function select(opts) {
  const root = path.resolve(required(opts, '--records-root'));
  const outputDir = path.resolve(required(opts, '--output-dir'));
  const bundleDir = path.resolve(required(opts, '--bundle'));
  const conversionPath = path.resolve(required(opts, '--conversion-manifest'));
  const seed = opts['--seed'] ?? 'H011-checked-training-negatives-v1';
  if (Number(opts['--per-stratum'] ?? 2) !== 2) fail('--per-stratum must be 2 for the registered design');
  const bundleManifestBytes = await readFile(path.join(bundleDir, 'manifest.json'));
  const bundleManifest = JSON.parse(bundleManifestBytes.toString('utf8'));
  const resumePath = path.join(bundleDir, 'resume.json');
  const resumeBytes = await readFile(resumePath);
  const resumeSha256 = sha256(resumeBytes);
  if (!bundleManifest.files?.some(file => file.file === 'resume.json' && file.sha256 === resumeSha256)) fail('bundle resume.json hash does not match bundle manifest');
  const resume = JSON.parse(resumeBytes.toString('utf8'));
  const loader = resume.loader;
  if (!Array.isArray(loader?.shards)) fail('bundle resume has no frozen loader shard inventory');
  const conversionBytes = await readFile(conversionPath);
  const conversion = JSON.parse(conversionBytes.toString('utf8'));
  checkPreparedManifest(conversion);
  const family = conversion.decontamination.family_links;
  const familyPath = path.resolve(family.local_path);
  const familyStat = await stat(familyPath);
  const familyDigest = await hashFile(familyPath);
  if (family.bytes !== familyStat.size) fail('decontamination family-link snapshot byte count mismatch');
  if (familyDigest !== family.sha256) fail('decontamination family-link snapshot SHA256 mismatch');
  const familyManifestPath = familyPath.replace(/\.jsonl$/, '.manifest.json');
  if (family.source_manifest_sha256 && sha256(await readFile(familyManifestPath)) !== family.source_manifest_sha256)
    fail('decontamination family-link source manifest SHA256 mismatch');
  const rootPath = await realpath(root);
  if (path.resolve(loader.config?.prepared_root ?? '') !== rootPath) fail('prepared train root differs from bundle loader root');
  const converterShards = conversion.shards;
  const groups = new Map(); const selectedIdentities = new Set(); const selectedHashes = new Set();
  const sourceShards = [];
  const inventory = loader.shards.filter(shard => ['redfm', 'sredfm'].includes(shard.source));
  if (!inventory.length) fail('bundle loader inventory has no REDFM/SREDFM train shards');
  const inventoryStrata = new Set();
  for (const shard of inventory) {
    const inventoryKey = `${shard.source}\0${shard.language}`;
    if (inventoryStrata.has(inventoryKey)) fail(`duplicate loader train shard ${shard.source}/${shard.language}`);
    inventoryStrata.add(inventoryKey);
    const expectedPath = path.join(rootPath, shard.source, shard.language, 'train.jsonl');
    const resolvedShard = path.resolve(rootPath, shard.path);
    if (resolvedShard !== expectedPath) fail(`loader shard is not the admitted train path: ${shard.path}`);
    const converterShard = converterShards.find(item => item.source === shard.source && item.language === shard.language
      && item.split === 'train' && path.resolve(item.local_path) === expectedPath);
    if (!converterShard || converterShard.accepted !== shard.records) fail(`conversion manifest does not match loader shard ${shard.source}/${shard.language}`);
    const before = await stat(expectedPath);
    const digest = await hashFile(expectedPath);
    const after = await stat(expectedPath);
    if (digest !== shard.sha256 || before.size !== shard.bytes || after.size !== shard.bytes
      || before.mtimeMs !== after.mtimeMs) fail(`prepared shard bytes differ from frozen loader inventory: ${expectedPath}`);
    const group = { source: shard.source, language: shard.language, draws: 0, winners: [] };
    groups.set(inventoryKey, group);
    const file = await open(expectedPath, 'r');
    try {
      for (let draw = 0; draw < 64 && group.winners.length < 2; draw++) {
        group.draws++;
        const rank = sha256(Buffer.from(`${seed}\0${shard.source}\0${shard.language}\0${draw}`));
        const seek_byte_offset = Number(BigInt(`0x${rank.slice(0,16)}`) % BigInt(shard.bytes));
        const row = await readFullRecordAfterByte(file, seek_byte_offset, shard.bytes);
        if (!row) continue;
        const record = normalRecord(row.raw);
        if (record.split !== 'train' || record.source !== shard.source || record.language !== shard.language)
          fail(`${expectedPath}:${row.record_start_byte}: sampled row differs from admitted train identity`);
        if (!record.id || !Array.isArray(record.entities) || !Array.isArray(record.relations))
          fail(`${expectedPath}:${row.record_start_byte}: malformed prepared Record`);
        if (!record.relations.some(relation => relation.label !== 'NO_RELATION')) continue;
        const record_sha256 = recordHash(row.raw);
        const previous = group.winners.find(item => item.record.id === record.id);
        if (previous) {
          if (previous.record_sha256 !== record_sha256) fail(`conflicting duplicate document ${record.id}`);
          continue;
        }
        group.winners.push({ record, raw: row.raw, record_sha256, source_shard: expectedPath,
          draw_index: draw, draw_sha256: rank, seek_byte_offset, record_start_byte: row.record_start_byte });
      }
    } finally { await file.close(); }
    if (group.winners.length !== 2) fail(`could not draw two positive-bearing documents within64attempts: ${expectedPath}`);
    sourceShards.push({ path: expectedPath, source: shard.source, language: shard.language,
      sha256: digest, bytes: shard.bytes, records: shard.records, draws: group.draws });
    console.log(`verified ${shard.source}/${shard.language}: ${shard.bytes} bytes; selected2records in${group.draws}draws`);
  }
  const selected = [];
  const strata = [];
  for (const [key, group] of [...groups].sort(([a],[b]) => a.localeCompare(b))) {
    for (const item of group.winners) {
      const identity = `${item.record.source}\0${item.record.language}\0${item.record.id}`;
      if (selectedIdentities.has(identity)) fail(`duplicate selected document identity ${identity}`);
      if (selectedHashes.has(item.record_sha256)) fail(`duplicate selected canonical record hash ${item.record_sha256}`);
      selectedIdentities.add(identity); selectedHashes.add(item.record_sha256); selected.push(item);
    }
    strata.push({ source: group.source, language: group.language, draws: group.draws,
      selected_ids: group.winners.map(item => item.record.id),
      selected_record_sha256: group.winners.map(item => item.record_sha256),
      selected_byte_draws: group.winners.map(({draw_index, seek_byte_offset, record_start_byte}) =>
        ({draw_index, seek_byte_offset, record_start_byte})) });
  }
  if (!selected.length) fail('no positive-bearing REDFM/SREDFM train records in the admitted inventory');
  selected.sort((a,b) => a.record.source.localeCompare(b.record.source) || a.record.language.localeCompare(b.record.language)
    || a.draw_index - b.draw_index || a.record.id.localeCompare(b.record.id));
  const recordsBytes = Buffer.concat(selected.flatMap(item => [item.raw, Buffer.from('\n')]));
  const selection = { format: 'checked-training-selection-v3', seed, per_stratum: 2, max_draws_per_stratum:64,
    sampling_method:'Seeded whole-shard byte seeks, then the next complete positive-bearing record. Not uniform over documents; selection is affected by the previous line length.',
    records_file: 'train-records.jsonl', records_file_sha256: sha256(recordsBytes),
    source_root: rootPath, bundle_manifest_sha256: sha256(bundleManifestBytes), resume_sha256: resumeSha256,
    conversion_manifest_path: conversionPath, conversion_manifest_sha256: sha256(conversionBytes),
    family_links_path: familyPath, family_links_sha256: familyDigest,
    source_shards: sourceShards,
    selected_records: selected.map(({record, record_sha256, source_shard, draw_index, draw_sha256, seek_byte_offset, record_start_byte}) => ({
      split: record.split, source: record.source, language: record.language, id: record.id,
      record_sha256, source_shard, draw_index, draw_sha256, seek_byte_offset, record_start_byte })), strata };
  selection.selection_identity = sha256(Buffer.from(stable(selection)));
  await mkdir(outputDir, { recursive: true });
  await atomic(path.join(outputDir, 'train-records.jsonl'), recordsBytes);
  await atomic(path.join(outputDir, 'selection.json'), Buffer.from(`${JSON.stringify(selection, null, 2)}\n`));
  console.log(`selected ${selected.length} frozen train records across ${strata.length} strata; identity=${selection.selection_identity}`);
}
export function baselineTarget(record, subject, object, predicate) {
  const identities = [subject, object].map(endpoint => {
    const exact = [];
    record.entities.forEach((entity, index) => {
      if (entity.mentions?.some(mention => mention.start === endpoint.start_byte && mention.end === endpoint.end_byte)) exact.push(index);
    });
    if (exact.length > 1) return { kind: 'ambiguous', entities: exact };
    if (exact.length === 1) return { kind: 'known', entity: exact[0] };
    const overlap = record.entities.some((entity, index) => record.relations.some(relation =>
      relation.label !== 'NO_RELATION' && (relation.subject === index || relation.object === index)
      && entity.mentions?.some(mention => endpoint.start_byte < mention.end && endpoint.end_byte > mention.start
        && (endpoint.start_byte < mention.start || endpoint.end_byte > mention.end))));
    return overlap ? { kind: 'boundary_error' } : { kind: 'missing' };
  });
  if (identities.some(identity => identity.kind === 'boundary_error'))
    return { value: false, why: 'baseline_boundary_error_negative', identities };
  if (identities.some(identity => identity.kind !== 'known'))
    return { value: null, why: 'baseline_entity_identity_unresolved', identities };
  const [subjectId, objectId] = identities.map(identity => identity.entity);
  const positive = record.relations.some(relation => relation.subject === subjectId && relation.object === objectId && relation.label === predicate);
  return positive ? { value: true, why: 'exact_native_positive', identities }
    : { value: null, why: 'partial_source_unrated_predicate_is_unknown', identities };
}
function span(tuple, side, textBytes) {
  const value = tuple[`${side}_span`];
  if (!value || !Number.isSafeInteger(value.start_byte) || !Number.isSafeInteger(value.end_byte)
      || value.start_byte < 0 || value.start_byte >= value.end_byte || value.end_byte > textBytes.length) fail(`invalid ${side} byte span`);
  let surface;
  try { surface = encoder.decode(textBytes.subarray(value.start_byte, value.end_byte)); }
  catch { fail(`${side} span cuts or contains invalid UTF-8`); }
  return { start_byte: value.start_byte, end_byte: value.end_byte, surface };
}
function allocate(strata, cap) {
  const total = strata.reduce((sum, item) => sum + item.candidates.length, 0);
  const target = Math.min(cap, total);
  if (target === total) return strata.map(item => item.candidates.length);
  const allocation = strata.map(item => target * item.candidates.length / total);
  const counts = allocation.map(Math.floor);
  let remaining = target - counts.reduce((sum, value) => sum + value, 0);
  const order = allocation.map((value, index) => ({ index, remainder: value - counts[index], key: strata[index].key }))
    .sort((a,b) => b.remainder - a.remainder || a.key.localeCompare(b.key));
  for (const item of order) { if (!remaining) break; if (counts[item.index] < strata[item.index].candidates.length) { counts[item.index]++; remaining--; } }
  return counts;
}
async function sample(opts) {
  const selectionPath = path.resolve(required(opts, '--selection'));
  const recordsPath = path.resolve(required(opts, '--records'));
  const tuplePath = path.resolve(required(opts, '--tuples'));
  const bundlePath = path.resolve(required(opts, '--bundle'));
  const binaryPath = path.resolve(required(opts, '--binary'));
  const outputPath = path.resolve(required(opts, '--output'));
  const cap = Number(opts['--max-items'] ?? 600);
  if (!Number.isSafeInteger(cap) || cap < 1 || cap > 600) fail('--max-items must be an integer in 1..600');
  const selection = JSON.parse(await readFile(selectionPath, 'utf8'));
  const { selection_identity: frozenIdentity, ...selectionBody } = selection;
  if (!frozenIdentity || sha256(Buffer.from(stable(selectionBody))) !== frozenIdentity) fail('frozen selection identity is invalid');
  const recordRows = [];
  const selectedInputBytes = await readFile(recordsPath);
  for (let start = 0, line = 1; start < selectedInputBytes.length; line++) {
    const newline = selectedInputBytes.indexOf(0x0a, start);
    const end = newline < 0 ? selectedInputBytes.length : newline;
    const raw = selectedInputBytes.subarray(start, end);
    if (!raw.length) fail(`${recordsPath}:${line}: blank selected record`);
    let record; try { record = normalRecord(raw); } catch (error) { fail(`${recordsPath}:${line}: ${error.message}`); }
    recordRows.push({ record, raw, hash: recordHash(raw) });
    start = end + 1;
  }
  const recordsDigest = { sha256: sha256(selectedInputBytes), bytes: selectedInputBytes.length, records: recordRows.length };
  if (selection.records_file_sha256 !== recordsDigest.sha256) fail('selected records bytes differ from frozen selection');
  const expected = selection.selected_records;
  if (!Array.isArray(expected) || expected.length !== recordRows.length) fail('selected records have missing or extra documents');
  const recordByHash = new Map(); const identities = new Set(); const recordHashes = new Set();
  recordRows.forEach(({record, hash}, index) => {
    const frozen = expected[index]; const identity = `${record.source}\0${record.language}\0${record.id}`;
    if (record.split !== 'train' || !['redfm','sredfm'].includes(record.source)) fail(`selected row ${index+1} is not a supported train record`);
    if (identities.has(identity)) fail(`duplicate selected record identity ${identity}`);
    if (recordHashes.has(hash)) fail(`duplicate selected record hash ${hash}`);
    identities.add(identity); recordHashes.add(hash);
    if (hash !== frozen.record_sha256 || record.source !== frozen.source || record.language !== frozen.language || record.id !== frozen.id || record.split !== frozen.split)
      fail(`selected document order/identity/hash changed at row ${index+1}`);
    recordByHash.set(hash, record);
  });
  const manifestBytes = await readFile(path.join(bundlePath, 'manifest.json'));
  const bundleManifest = JSON.parse(manifestBytes.toString('utf8'));
  const actualModelHash = await hashFile(path.join(bundlePath, 'model.bpk'));
  if (actualModelHash !== MODEL_SHA256) fail('bundle model SHA256 differs from registered source model');
  if (!bundleManifest.files?.some(file => file.file === 'model.bpk' && file.sha256 === actualModelHash)) fail('bundle model hash does not match its manifest');
  const config = JSON.parse(await readFile(path.join(bundlePath, 'config.json'), 'utf8'));
  const nativeLabels = new Map(config.output_schemas.map(schema => [schema.id,
    new Set(Object.keys(schema.label_mapping).filter(label => label !== config.ontology.no_relation))]));
  if (!nativeLabels.has('redfm') || !nativeLabels.has('sredfm')) fail('bundle lacks required native source schemas');
  const tuples = JSON.parse(await readFile(tuplePath, 'utf8'));
  if (tuples.format !== 'checked-training-tuples-v1') fail('unexpected tuple output format');
  if (tuples.model_sha256 !== MODEL_SHA256 || tuples.model_sha256 !== actualModelHash) fail('tuple/model identity mismatch');
  if (tuples.evaluator_sha256 !== await hashFile(binaryPath)) fail('tuple collector binary hash mismatch');
  if (tuples.bundle_sha256 !== sha256(manifestBytes)) fail('tuple bundle manifest hash mismatch');
  if (tuples.input_records_sha256 !== recordsDigest.sha256) fail('tuple input-record bytes hash mismatch');
  if (!Array.isArray(tuples.records) || tuples.records.length !== expected.length) fail('tuple output has missing or extra documents');
  const strataMap = new Map(); const candidateMap = new Map();
  for (let index = 0; index < expected.length; index++) {
    const frozen = expected[index]; const record = recordByHash.get(frozen.record_sha256); const emitted = tuples.records[index];
    if (!emitted || emitted.split !== 'train' || emitted.record_sha256 !== frozen.record_sha256
        || emitted.source !== frozen.source || emitted.language !== frozen.language || emitted.id !== frozen.id)
      fail(`tuple document order/identity/hash changed at row ${index+1}`);
    if (!Array.isArray(emitted.tuples)) fail(`tuple row ${index+1} has no tuples array`);
    if (!nativeLabels.get(record.source)) fail(`record has no matching bundle schema: ${record.source}`);
    const textBytes = Buffer.from(record.text, 'utf8');
    const key = `${record.source}\0${record.language}`;
    if (!strataMap.has(key)) strataMap.set(key, { key, source: record.source, language: record.language, candidates: [] });
    emitted.tuples.forEach((tuple, tupleIndex) => {
      if (!tuple || typeof tuple.predicate_id !== 'string' || !nativeLabels.get(record.source).has(tuple.predicate_id)) fail(`tuple predicate is absent from native ${record.source} schema`);
      const subject = span(tuple, 'subject', textBytes); const object = span(tuple, 'object', textBytes);
      if (!tuple.predicate_id.startsWith(`${record.source}:`)) fail('tuple predicate is not native to its source schema');
      const baseline = baselineTarget(record, subject, object, tuple.predicate_id);
      if (baseline.value === true) return;
      const candidateId = assertionId(frozen.record_sha256, subject, tuple.predicate_id, object);
      let candidate = candidateMap.get(candidateId);
      if (!candidate) {
        candidate = { candidate_id: candidateId, record, frozen, subject, object, predicate_id: tuple.predicate_id,
          baseline_fact_target: baseline, tuple_indices: [] };
        candidateMap.set(candidateId, candidate);
        strataMap.get(key).candidates.push(candidate);
      }
      candidate.tuple_indices.push(tupleIndex);
    });
  }
  const strata = [...strataMap.values()].filter(item => item.candidates.length).sort((a,b) => a.key.localeCompare(b.key));
  const counts = allocate(strata, cap); const output = []; const design = [];
  strata.forEach((stratum, index) => {
    const N = stratum.candidates.length; const n = counts[index];
    stratum.candidates.sort((a,b) => sha256(Buffer.from(`${selection.seed}\0${a.candidate_id}`)).localeCompare(sha256(Buffer.from(`${selection.seed}\0${b.candidate_id}`)))
      || a.candidate_id.localeCompare(b.candidate_id));
    design.push({ source: stratum.source, language: stratum.language, N_h: N, n_h: n,
      inclusion_probability: n / N, design_weight: n ? N / n : null });
    for (const item of stratum.candidates.slice(0, n)) {
      output.push({ candidate_id: item.candidate_id, record_sha256: item.frozen.record_sha256,
        document_id: item.record.id, source: item.record.source, language: item.record.language, split: 'train',
        subject_text: item.subject.surface, subject_span_bytes: [item.subject.start_byte, item.subject.end_byte],
        object_text: item.object.surface, object_span_bytes: [item.object.start_byte, item.object.end_byte],
        predicate_id: item.predicate_id, document_text: item.record.text,
        baseline_fact_target: item.baseline_fact_target, occurrence_count: item.tuple_indices.length,
        tuple_indices: item.tuple_indices, N_h: N, n_h: n, inclusion_probability: n / N, design_weight: N / n });
    }
  });
  output.sort((a,b) => a.source.localeCompare(b.source) || a.language.localeCompare(b.language) || a.candidate_id.localeCompare(b.candidate_id));
  const outputBytes = Buffer.concat(output.map(item => Buffer.from(`${JSON.stringify(item)}\n`)));
  const manifest = { format: 'checked-training-audit-items-v2', seed: selection.seed,
    selection_identity: selection.selection_identity, model_sha256: tuples.model_sha256,
    evaluator_sha256: tuples.evaluator_sha256, bundle_manifest_sha256: tuples.bundle_sha256,
    input_records_sha256: tuples.input_records_sha256, tuple_output_sha256: sha256(await readFile(tuplePath)),
    selected_records_path: recordsPath, selection_path: selectionPath, tuple_output_path: tuplePath,
    bundle_path: bundlePath, binary_path: binaryPath, source_root: selection.source_root,
    conversion_manifest_path: selection.conversion_manifest_path,
    conversion_manifest_sha256: selection.conversion_manifest_sha256,
    source_shards: selection.source_shards, sampling_cap: cap, candidate_count: candidateMap.size,
    sampled_count: output.length, strata: design, sample_sha256: sha256(outputBytes) };
  await atomic(outputPath, outputBytes);
  await atomic(`${outputPath}.manifest.json`, Buffer.from(`${JSON.stringify(manifest, null, 2)}\n`));
  console.log(`sampled ${output.length}/${candidateMap.size} unique non-positive assertions across ${design.length} strata`);
}
async function main() {
  const [command, ...args] = process.argv.slice(2);
  const opts = options(args);
  if (command === 'select') await select(opts);
  else if (command === 'sample') await sample(opts);
  else fail('usage: bun experiments/tools/collect-training-assertions.mjs select|sample --option value ...');
}
if (import.meta.main) main().catch(error => { console.error(`collect-training-assertions: ${error.message}`); process.exitCode = 1; });
