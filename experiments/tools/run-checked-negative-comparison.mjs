#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { appendFile, chmod, cp, copyFile, lstat, mkdir, open, readFile, readlink, readdir, realpath, rename, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { recordHash } from './collect-training-assertions.mjs';
import { parseTrainingJSON, requireNoProbeRecovery, trainProbeSegments, verifiedProbeBundle } from './probe-resume.mjs';
import { ROOT, assertPairedResume, budgetArithmetic, evaluationEnvironment, executionContext, pairedUpdateEvidence, probeOptions, requirePrerequisiteSurvival, resolveRegistration, trainingEnvironment, withProductionService } from './runner.mjs';

const TOOL = fileURLToPath(import.meta.url);
const H012_INITIAL_MODEL = '44a94fe4431c14c9d0c66106a8433131480e33029241b7ea123943a5918fa39b';
const TARGET_UPDATES = 52, CHECKPOINT_OFFSETS = [0, 13, 26, 39, 52];
const H011_ANNOTATION_MODEL = 'fc664f0d14657ee41c2df6f78d8942ec170fea33a447f84ec1644f62576eedd9';
const REQUIRED_RUNTIME_CWD = '/home/christos/dre-scratch/triplet-runs/roi-gpu-20261103/source';
const fail = message => { throw Error(message); };
const assert = (value, message) => { if (!value) fail(message); };
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
async function hashFile(path) { return sha(await readFile(path)); }
const textJSON = value => JSON.stringify(value, (_key, item) => typeof item === 'bigint' ? `h012_bigint_token_${item}` : item, 2)
  .replace(/"h012_bigint_token_(-?\d+)"/g, '$1') + '\n';
async function writeResetBundle(source, destination, options, expectedManifest) {
  await mkdir(dirname(destination), { recursive: true });
  await mkdir(destination);
  const manifestPath = join(source, 'manifest.json'), manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
  assert(await hashFile(manifestPath) === expectedManifest, 'initial bundle manifest changed during arm preparation');
  for (const item of manifest.files) {
    assert(item.file && !item.file.includes('/') && !item.file.includes('\\') && item.file !== '.' && item.file !== '..', 'bundle manifest has an unsafe member');
    await copyFile(join(source, item.file), join(destination, item.file));
  }
  const resumePath = join(destination, 'resume.json'), resumeText = await readFile(resumePath, 'utf8');
  const resume = parseTrainingJSON(resumeText);
  const originalOptions = JSON.parse(resumeText, (_key, value, context) =>
    typeof value === 'number' ? JSON.rawJSON(context.source) : value).recorded_options;
  const sourceState = parseTrainingJSON(await readFile(join(source, 'resume.json'), 'utf8'));
  assert(sourceState.next_step === resume.next_step && sourceState.total_steps === 10000
    && sourceState.consumed_tokens === resume.consumed_tokens && sourceState.rng_seed === resume.rng_seed,
    'initial resume cursors changed while copying');
  resume.loader = null;
  resume.recorded_options = Object.fromEntries(Object.entries(options).map(([key, value]) =>
    [key, isDeepStrictEqual(sourceState.recorded_options[key], value) ? originalOptions[key] : value]));
  await chmod(resumePath, (await stat(resumePath)).mode | 0o200);
  await writeFile(resumePath, textJSON(resume), { flag: 'w' });
  const updated = await readFile(resumePath), member = manifest.files.find(file => file.file === 'resume.json');
  assert(member, 'bundle manifest does not register resume.json');
  member.sha256 = sha(updated);
  await writeFile(join(destination, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`, { flag: 'w' });
  const checked = await verifiedProbeBundle(destination);
  assert(checked.state.loader === null && checked.state.next_step === sourceState.next_step
    && checked.state.total_steps === sourceState.total_steps && checked.state.consumed_tokens === sourceState.consumed_tokens
    && checked.state.rng_seed === sourceState.rng_seed, 'explicit loader-reset bundle changed a preserved native cursor');
  assert(await hashFile(join(destination, 'model.bpk')) === await hashFile(join(source, 'model.bpk'))
    && await hashFile(join(destination, 'optimizer.bpk')) === await hashFile(join(source, 'optimizer.bpk')),
    'loader-reset bundle changed model or optimizer bytes');
  return { path: destination, manifest_sha256: await hashFile(join(destination, 'manifest.json')),
    resume_sha256: await hashFile(resumePath), model_sha256: await hashFile(join(destination, 'model.bpk')),
    optimizer_sha256: await hashFile(join(destination, 'optimizer.bpk')), next_step: checked.state.next_step,
    consumed_tokens: String(checked.state.consumed_tokens), rng_seed: String(checked.state.rng_seed), loader_reset: true };
}
async function setReadonly(directory) {
  const info = await stat(directory);
  if (info.isDirectory()) for (const name of await readdir(directory)) await setReadonly(join(directory, name));
  await chmod(directory, info.mode & ~0o222);
}
async function removePartial(directory) {
  try {
    const info = await stat(directory);
    if (info.isDirectory()) for (const name of await readdir(directory)) await removePartial(join(directory, name));
    await chmod(directory, info.mode | 0o200);
  } catch (error) { if (error.code === 'ENOENT') return; throw error; }
  await rm(directory, { recursive: true, force: true });
}
async function captureSnapshot(latest, destination, target) {
  const temporary = `${destination}.partial`;
  for (let attempt = 1; attempt <= 10; attempt++) {
    let before;
    try { before = await verifiedProbeBundle(latest); }
    catch { await removePartial(temporary).catch(() => {}); if (attempt < 10) await Bun.sleep(3000); continue; }
    if (before.state.next_step !== target) fail(`missed exact snapshot step ${target}; latest is ${before.state.next_step}`);
    await removePartial(temporary).catch(error => { throw error; });
    try {
      await cp(latest, temporary, { recursive: true, dereference: true, errorOnExist: true, force: false });
      const copied = await verifiedProbeBundle(temporary, before.manifest_sha256);
      const after = await verifiedProbeBundle(latest);
      if (copied.state.next_step !== target || after.state.next_step !== target || after.manifest_sha256 !== before.manifest_sha256)
        fail(`latest changed while copying snapshot step ${target}`);
      await setReadonly(temporary);
      await verifiedProbeBundle(temporary, before.manifest_sha256);
      await rename(temporary, destination);
      return { path: destination, step: target, manifest_sha256: before.manifest_sha256,
        model_sha256: await hashFile(join(destination, 'model.bpk')), attempts: attempt };
    } catch (error) {
      await removePartial(temporary).catch(() => {});
      if (attempt === 10) throw Error(`snapshot ${target} failed after 10 verified retries: ${error.message}`);
      await Bun.sleep(3000);
    }
  }
  fail(`snapshot ${target} was not captured`);
}
function parseArgs(args) {
  const result = { command: args.shift() };
  while (args.length) {
    const key = args.shift();
    if (!['prepare', 'run'].includes(result.command) || !key.startsWith('--') || result[key] !== undefined || !args.length || args[0].startsWith('--')) fail(`invalid argument ${key}`);
    result[key] = args.shift();
  }
  if (!['prepare', 'run'].includes(result.command)) fail('usage: run-checked-negative-comparison.mjs prepare|run --plan /absolute/plan.json');
  if (!result['--plan'] || !isAbsolute(result['--plan'])) fail('--plan must name an absolute JSON path');
  return result;
}
function parseJsonl(bytes, filename) {
  const text = bytes.toString('utf8'), lines = text.split(/\r?\n/).filter(Boolean);
  return lines.map((line, index) => {
    try { return { raw: line, value: JSON.parse(line), line: index + 1 }; }
    catch (error) { fail(`${filename}:${index + 1}: ${error.message}`); }
  });
}
async function walk(directory) {
  const result = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isSymbolicLink()) fail(`source prepared corpus contains a symlink: ${path}`);
    if (entry.isDirectory()) result.push(...await walk(path)); else if (entry.isFile()) result.push(path);
  }
  return result.sort();
}
function validateAbs(plan, key) { assert(typeof plan[key] === 'string' && resolve(plan[key]) === plan[key], `${key} must be an absolute canonical path`); return plan[key]; }
async function createMiniCorpus(plan, root, selectedBytes, selectionBytes) {
  const selection = JSON.parse(selectionBytes), rows = parseJsonl(selectedBytes, plan.records);
  assert(selection.records_file_sha256 === sha(selectedBytes) && rows.length === selection.selected_records?.length,
    'frozen selected records differ from selection manifest');
  const expected = selection.selected_records, seenHashes = new Set(), shards = new Map();
  for (let index = 0; index < rows.length; index++) {
    const { raw, value: record } = rows[index], digest = recordHash(raw), selected = expected[index];
    assert(record.split === 'train' && ['redfm', 'sredfm'].includes(record.source), `selected row ${index + 1} is not an admitted train record`);
    assert(digest === selected.record_sha256 && record.source === selected.source && record.language === selected.language && record.id === selected.id,
      `frozen record identity/hash mismatch at row ${index + 1}`);
    assert(!seenHashes.has(digest), `duplicate selected training record hash ${digest}`); seenHashes.add(digest);
    const stratum = `${record.source}\0${record.language}`;
    if (!shards.has(stratum)) shards.set(stratum, { source: record.source, language: record.language, rows: [] });
    shards.get(stratum).rows.push(`${raw}\n`);
  }
  assert(seenHashes.size === rows.length && rows.length === 46, 'selected H011 mini-corpus must contain its exact 46 unique frozen train rows');
  const sourceFiles = await walk(plan.original_prepared_root), copied = [];
  await mkdir(root, { recursive: true });
  for (const sourcePath of sourceFiles) {
    const rel = relative(plan.original_prepared_root, sourcePath), pieces = rel.split(sep);
    const split = pieces.at(-1)?.replace(/\.jsonl$/, '');
    if (!['validation', 'test'].includes(split)) continue;
    const destination = join(root, rel); await mkdir(dirname(destination), { recursive: true });
    await symlink(sourcePath, destination); copied.push({ source: sourcePath, destination, sha256: await hashFile(sourcePath), split });
  }
  const trainFiles = [];
  for (const shard of shards.values()) {
    const destination = join(root, shard.source, shard.language, 'train.jsonl');
    await mkdir(dirname(destination), { recursive: true });
    const bytes = Buffer.from(shard.rows.join(''));
    await writeFile(destination, bytes, { flag: 'wx' });
    trainFiles.push({ path: destination, records: shard.rows.length, sha256: sha(bytes), source: shard.source, language: shard.language });
  }
  assert(trainFiles.reduce((sum, row) => sum + row.records, 0) === rows.length, 'mini-corpus dropped a selected training row');
  return { root, original_prepared_root: plan.original_prepared_root, records: rows.length,
    selection_identity: selection.selection_identity, records_sha256: sha(selectedBytes),
    selection_sha256: sha(selectionBytes), train_shards: trainFiles, nontrain_symlinks: copied };
}
async function verifyMiniCorpus(corpus) {
  const expected = [...corpus.train_shards.map(row => row.path), ...corpus.nontrain_symlinks.map(row => row.destination)].sort();
  const found = [];
  const visit = async directory => {
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) await visit(path);
      else if (entry.isFile() || entry.isSymbolicLink()) found.push(path);
      else fail(`unexpected mini-corpus filesystem entry: ${path}`);
    }
  };
  await visit(corpus.root);
  assert(JSON.stringify(found.sort()) === JSON.stringify(expected), 'mini-corpus has missing or extra files, including unselected training shards');
  for (const shard of corpus.train_shards) assert(await hashFile(shard.path) === shard.sha256, `frozen mini-corpus train shard changed: ${shard.path}`);
  for (const link of corpus.nontrain_symlinks) {
    const info = await lstat(link.destination);
    assert(info.isSymbolicLink() && await readlink(link.destination) === link.source, `original nontrain shard is no longer symlinked: ${link.destination}`);
    assert(await hashFile(link.destination) === link.sha256 && await hashFile(link.source) === link.sha256,
      `original validation/test shard changed: ${link.source}`);
  }
}
async function prepare(plan) {
  for (const key of ['original_prepared_root', 'records', 'selection', 'annotations', 'base_bundle', 'base_options', 'output_dir', 'h012_entry', 'working_directory']) validateAbs(plan, key);
  assert(plan.working_directory === REQUIRED_RUNTIME_CWD, `native training/evaluation must run from ${REQUIRED_RUNTIME_CWD}`);
  assert(plan.test_index === 0, 'H012 comparison registration must use its committed test index');
  assert(Number.isFinite(plan.planned_pause_minutes) && plan.planned_pause_minutes > 298 / 60 && plan.planned_pause_minutes <= 240,
    'planned pause must exceed the 298-second resume grace and remain within the 240-minute daily cap');
  const h011Path = join(dirname(plan.h012_entry), 'H011-checked-training-negatives.json');
  const h011 = await resolveRegistration(h011Path);
  await requirePrerequisiteSurvival({ entry: h011Path, id: h011.entry.id, entry_commit: h011.entry_commit,
    entry_sha256: h011.entry_sha256, directory: join(ROOT, h011.entry.id, 'test-1'), prerequisites: [0], draft: false });
  const h012 = await resolveRegistration(plan.h012_entry);
  assert(h012.entry.id === 'H012-checked-negative-quality' && h012.entry.review?.status === 'approved'
    && h012.entry.tests?.[plan.test_index], 'prepare requires committed approved H012 registration and test index');
  const [recordsBytes, selectionBytes, annotationBytes, baseOptionsBytes] = await Promise.all([plan.records, plan.selection, plan.annotations, plan.base_options].map(path => readFile(path)));
  const selection = JSON.parse(selectionBytes), annotations = JSON.parse(annotationBytes), base = JSON.parse(baseOptionsBytes);
  assert(annotations.version === 1 && annotations.kind === 'checked_training_negatives' && Array.isArray(annotations.documents), 'invalid frozen H011 checked-negative annotation artifact');
  assert(annotations.source_model_sha256 === H011_ANNOTATION_MODEL,
    'H011 annotation provenance must remain pinned to its collection model, independent of the H012 raw initialization');
  assert(annotations.input_records_sha256 === sha(recordsBytes) && annotations.selection_sha256 === sha(selectionBytes), 'H011 annotation artifact is not bound to the selected H011 training records');
  assert(annotations.documents.length === selection.selected_records.length && annotations.documents.every((row, i) => row.split === 'train'
    && row.record_sha256 === selection.selected_records[i].record_sha256
    && row.source === selection.selected_records[i].source && row.language === selection.selected_records[i].language
    && row.id === selection.selected_records[i].id), 'H011 annotations are not the exact frozen train-only cohort');
  const originalBundle = await realpath(plan.base_bundle), verified = await verifiedProbeBundle(originalBundle);
  assert(await hashFile(join(originalBundle, 'model.bpk')) === H012_INITIAL_MODEL, 'initial raw H009 step-2015 model checksum differs from the registered shared warm-start');
  assert(originalBundle.endsWith('/snapshots/step-2015') && verified.state.next_step === 2015,
    'H012 must warm-start the exact native H009 raw step-2015 checkpoint');
  assert(verified.state.total_steps === 10000, 'initial checkpoint must retain the original 10000-step schedule');
  const sourceManifestPath = join(originalBundle, 'manifest.json'), manifest = JSON.parse(await readFile(sourceManifestPath, 'utf8'));
  const byName = new Map(manifest.files.map(file => [file.file, file.sha256])), manifestSha = await hashFile(sourceManifestPath);
  assert(byName.get('model.bpk') === H012_INITIAL_MODEL && byName.has('optimizer.bpk'), 'H009 raw warm-start bundle lacks the pinned model or optimizer');
  const savedOptions = verified.state.recorded_options;
  assert(savedOptions && typeof savedOptions === 'object', 'initial checkpoint lacks recorded training options');
  assert(base.checked_root === savedOptions.checked_root && (base.steps === 10000 || base.total_steps === 10000),
    'base options changed validation policy or original 10000-step schedule');
  for (const [key, value] of Object.entries(base)) {
    if (['prepared_root', 'output', 'eval_interval', 'checked_training_negatives'].includes(key)) continue;
    assert(JSON.stringify(value) === JSON.stringify(savedOptions[key]), `base training option ${key} differs from frozen H009 settings`);
  }
  const dataRoot = join(plan.output_dir, 'mini-corpus'); await mkdir(plan.output_dir, { recursive: true });
  const corpus = await createMiniCorpus(plan, dataRoot, recordsBytes, selectionBytes);
  const descriptorPath = resolve(plan.output_dir, 'checked-training-negatives.json');
  assert(descriptorPath !== plan.annotations, 'annotation artifact destination must not overwrite its source');
  await writeFile(descriptorPath, annotationBytes, { flag: 'wx' });
  const controlDir = join(plan.output_dir, 'control'), treatmentDir = join(plan.output_dir, 'treatment');
  const commonOptions = { ...savedOptions, ...base, prepared_root: dataRoot, eval_interval: Number.MAX_SAFE_INTEGER, checkpoint_steps: 1 };
  delete commonOptions.checked_training_negatives;
  const controlOptions = { ...commonOptions, output: controlDir };
  const treatmentOptions = { ...commonOptions, output: treatmentDir,
    checked_training_negatives: { path: descriptorPath, sha256: sha(annotationBytes) } };
  for (const key of new Set([...Object.keys(controlOptions), ...Object.keys(treatmentOptions)])) {
    if (['output', 'checked_training_negatives'].includes(key)) continue;
    assert(JSON.stringify(controlOptions[key]) === JSON.stringify(treatmentOptions[key]), `paired native options unexpectedly differ in ${key}`);
  }
  assert(controlOptions.checkpoint_steps === 1 && treatmentOptions.checkpoint_steps === 1,
    'paired snapshot capture requires explicit shared one-update checkpoint cadence');
  const controlBundle = await writeResetBundle(originalBundle, join(controlDir, 'initial'), controlOptions, manifestSha);
  const treatmentBundle = await writeResetBundle(originalBundle, join(treatmentDir, 'initial'), treatmentOptions, manifestSha);
  assert(controlBundle.model_sha256 === treatmentBundle.model_sha256 && controlBundle.optimizer_sha256 === treatmentBundle.optimizer_sha256
    && controlBundle.next_step === treatmentBundle.next_step && controlBundle.consumed_tokens === treatmentBundle.consumed_tokens
    && controlBundle.rng_seed === treatmentBundle.rng_seed, 'paired dataset-transfer snapshots differ outside the supervision descriptor');
  await setReadonly(join(controlDir, 'initial'));
  await setReadonly(join(treatmentDir, 'initial'));
  const controlOptionsPath = join(plan.output_dir, 'control-options.json'), treatmentOptionsPath = join(plan.output_dir, 'treatment-options.json');
  await writeFile(controlOptionsPath, textJSON(controlOptions), { flag: 'wx' });
  await writeFile(treatmentOptionsPath, textJSON(treatmentOptions), { flag: 'wx' });
  const outputs = { initial_model_sha256: byName.get('model.bpk'), initial_optimizer_sha256: byName.get('optimizer.bpk'),
    initial_bundle_manifest_sha256: manifestSha, initial_resume_sha256: await hashFile(join(originalBundle, 'resume.json')),
    initial_next_step: verified.state.next_step, total_steps: verified.state.total_steps,
    consumed_tokens: String(verified.state.consumed_tokens), rng_seed: String(verified.state.rng_seed),
    control_bundle: controlBundle, treatment_bundle: treatmentBundle, mini_corpus: corpus,
    annotation_sha256: sha(annotationBytes), checked_descriptor_path: descriptorPath,
    control_options: controlOptionsPath, treatment_options: treatmentOptionsPath,
    control_options_sha256: await hashFile(controlOptionsPath), treatment_options_sha256: await hashFile(treatmentOptionsPath),
    updates: TARGET_UPDATES, checkpoint_offsets: CHECKPOINT_OFFSETS,
    expected_checkpoint_steps: CHECKPOINT_OFFSETS.map(offset => verified.state.next_step + offset),
    original_bundle: originalBundle, test_index: plan.test_index, h012_entry: plan.h012_entry,
    required_working_directory: plan.working_directory, planned_pause_minutes: plan.planned_pause_minutes,
    fixed_evaluation: { draws: 16, bootstrap: 200, seed: 20261016, threads: 1, documents: 216 },
    service: 'dre-shared-scorer-20261101.service', gpu_lock: '/tmp/dre-gpu.lock',
    runner_lock: '/home/christos/dre-scratch/experiments/runner.lock',
    prerequisite: { entry: join(dirname(plan.h012_entry), 'H011-checked-training-negatives.json'),
      test: 0, required_verdict: 'SURVIVES' },
    capture_offsets: CHECKPOINT_OFFSETS.slice(1), snapshot_policy: 'Copy exact saved bundle at steps +13,+26,+39,+52; average all five including initial before same native216 evaluator.' };
  const manifestPath = join(plan.output_dir, 'comparison-preparation.json');
  await writeFile(manifestPath, `${JSON.stringify(outputs, null, 2)}\n`, { flag: 'wx' });
  console.log(JSON.stringify({ prepared: manifestPath, train_rows: corpus.records, checkpoints: outputs.expected_checkpoint_steps,
    initial_model_sha256: outputs.initial_model_sha256, initial_optimizer_sha256: outputs.initial_optimizer_sha256 }));
  return outputs;
}
async function run(plan, sourcePlan) {
  const throughUpdates = plan.through_updates ?? 6;
  assert(throughUpdates === 6 || throughUpdates === TARGET_UPDATES, 'run must stop after the six-update prefix or the complete 52-update comparison');
  const prep = JSON.parse(await readFile(resolve(plan.preparation_manifest), 'utf8'));
  assert(prep.updates === TARGET_UPDATES && JSON.stringify(prep.checkpoint_offsets) === JSON.stringify(CHECKPOINT_OFFSETS),
    'comparison is not the complete fixed 52-update/five-checkpoint protocol');
  assert(prep.total_steps === 10000 && prep.initial_model_sha256 === H012_INITIAL_MODEL, 'initial raw model or original learning-rate schedule changed');
  assert(prep.mini_corpus.original_prepared_root === plan.original_prepared_root
    && plan.working_directory === REQUIRED_RUNTIME_CWD, 'run validation root or required native runtime cwd differs from preparation');
  await verifyMiniCorpus(prep.mini_corpus);
  assert(await hashFile(prep.checked_descriptor_path) === prep.annotation_sha256
    && await hashFile(prep.control_options) === prep.control_options_sha256
    && await hashFile(prep.treatment_options) === prep.treatment_options_sha256, 'prepared annotations/options changed');
  const h011Path = join(dirname(prep.h012_entry), 'H011-checked-training-negatives.json');
  const h011 = await resolveRegistration(h011Path);
  await requirePrerequisiteSurvival({ entry: h011Path, id: h011.entry.id, entry_commit: h011.entry_commit,
    entry_sha256: h011.entry_sha256, directory: join(ROOT, h011.entry.id, 'test-1'), prerequisites: [0], draft: false });
  const registered = await resolveRegistration(prep.h012_entry);
  assert(registered.entry.id === 'H012-checked-negative-quality' && registered.entry.review?.status === 'approved',
    'requires committed approved H012 registration');
  assert(registered.entry.tests?.[prep.test_index], 'H012 test index is absent');
  const smokePath = join(dirname(prep.control_options), 'admission', 'target-use-smoke.json');
  let smokeSha256 = null;
  if (throughUpdates === TARGET_UPDATES) {
    const smokeBytes = await readFile(smokePath), smoke = JSON.parse(smokeBytes);
    smokeSha256 = sha(smokeBytes);
    assert(smoke.passed === true && typeof plan.source_commit === 'string' && smoke.source_commit === plan.source_commit
      && /^[0-9a-f]{40,64}$/.test(plan.source_commit)
      && smoke.prod_train_sha256 === await hashFile(plan.prod_train)
      && smoke.eval_modes_sha256 === await hashFile(plan.eval_modes)
      && smoke.cubecl_toml_sha256 === await hashFile(join(plan.working_directory, 'cubecl.toml'))
      && smoke.checked_training_negatives_sha256 === prep.annotation_sha256
      && smoke.initial_model_sha256 === H012_INITIAL_MODEL && smoke.initial_step === prep.initial_next_step
      && smoke.control_final_step === prep.initial_next_step + 6 && smoke.treatment_final_step === prep.initial_next_step + 6
      && smoke.updates_per_arm === 6 && smoke.matched_inputs === true && smoke.finite_loss_and_gradients === true
      && smoke.exact_checked_false_mask_verified === true && Array.isArray(smoke.evidence_paths) && smoke.evidence_paths.length > 0,
    'H012 admission smoke does not prove the pinned source, exact trainer/evaluator/config binaries, and actual matched six-update checked-false target-use gate');
    for (const evidencePath of smoke.evidence_paths) {
      assert(isAbsolute(evidencePath), 'smoke evidence paths must be absolute');
      await stat(evidencePath);
    }
  }
  for (const key of ['prod_train', 'eval_modes', 'average_weights', 'working_directory', 'source_directory', 'original_prepared_root']) {
    assert(typeof plan[key] === 'string' && resolve(plan[key]) === plan[key], `${key} must be an absolute path`);
  }
  assert(await realpath(plan.source_directory) !== await realpath(plan.working_directory),
    'isolated build source must not be the production runtime checkout');
  for (const binary of ['prod_train', 'eval_modes', 'average_weights']) await stat(plan[binary]);
  const binaryHashes = Object.fromEntries(await Promise.all(['prod_train', 'eval_modes', 'average_weights']
    .map(async key => [key, await hashFile(plan[key])])));
  const cubeclSha256 = await hashFile(join(plan.working_directory, 'cubecl.toml'));
  const sourceResult = spawnSync('git', ['-C', plan.source_directory, 'rev-parse', 'HEAD'], { encoding: 'utf8' });
  assert(sourceResult.status === 0 && sourceResult.stdout.trim() === plan.source_commit,
    'isolated native source checkout HEAD differs from the independently pinned source_commit');
  assert(typeof plan.source_commit === 'string' && /^[0-9a-f]{40,64}$/.test(plan.source_commit)
    && /^[a-f0-9]{64}$/.test(plan.prod_train_sha256 ?? '')
    && /^[a-f0-9]{64}$/.test(plan.eval_modes_sha256 ?? '')
    && /^[a-f0-9]{64}$/.test(plan.average_weights_sha256 ?? '')
    && plan.cubecl_toml_sha256 === cubeclSha256
    && binaryHashes.prod_train === plan.prod_train_sha256 && binaryHashes.eval_modes === plan.eval_modes_sha256
    && binaryHashes.average_weights === plan.average_weights_sha256,
  'native source commit, trainer/evaluator SHA256 pins, or actual cubecl.toml SHA256 admission mismatch');
  let gpuRegressionSha256 = null;
  if (throughUpdates === 6) {
    assert(typeof plan.gpu_regression_binary === 'string' && resolve(plan.gpu_regression_binary) === plan.gpu_regression_binary
      && /^[a-f0-9]{64}$/.test(plan.gpu_regression_sha256 ?? ''),
    'six-update prefix requires an absolute GPU regression test binary and pinned SHA256');
    await stat(plan.gpu_regression_binary);
    gpuRegressionSha256 = await hashFile(plan.gpu_regression_binary);
    assert(gpuRegressionSha256 === plan.gpu_regression_sha256, 'GPU regression test binary SHA256 differs from its independent pin');
  }
  assert(Number.isSafeInteger(plan.max_restarts) && plan.max_restarts >= 1 && plan.max_restarts <= 15,
    'max_restarts must be an integer from1 through15');
  const budgetPath = join(ROOT, 'budget.jsonl');
  const historyText = await readFile(budgetPath, 'utf8').catch(error => { if (error.code === 'ENOENT') return ''; throw error; });
  const history = historyText.split('\n').filter(Boolean).map(line => JSON.parse(line));
  const budgetMinutes = plan.planned_pause_minutes;
  assert(Number.isFinite(budgetMinutes) && budgetMinutes > 298 / 60, 'run plan pause must exceed the 298-second resume grace');
  const budget = budgetArithmetic(history, budgetMinutes, 240);
  assert(budget.allowed, budget.arithmetic);
  if (plan.execute !== 'yes' && plan.execute !== 'locked') {
    console.log(JSON.stringify({ ready: true, budget: budget.arithmetic,
      command: `bun ${TOOL} run --plan ${sourcePlan} --through-updates ${throughUpdates} --execute yes`,
      requires_h011_survival: true, expected_updates_per_arm: throughUpdates,
      snapshots_per_arm: throughUpdates === 52 ? prep.expected_checkpoint_steps : [prep.initial_next_step],
      initial_bundles: [prep.control_bundle.path, prep.treatment_bundle.path] }));
    return;
  }
  if (plan.execute === 'yes') {
    const result = await new Promise((resolveResult, reject) => {
      const child = spawn('flock', ['--wait', '300', '/tmp/dre-gpu.lock', process.execPath, TOOL,
        'run', '--plan', sourcePlan, '--through-updates', String(throughUpdates), '--execute', 'locked'], { stdio: 'inherit' });
      child.once('error', reject); child.once('close', (code, signal) => resolveResult({ code, signal }));
    });
    if (result.code !== 0 || result.signal) fail(`GPU-locked comparison run exited ${result.code}/${result.signal}`);
    return;
  }
  const runnerLock = join(ROOT, 'runner.lock');
  let lock;
  try { lock = await open(runnerLock, 'wx'); }
  catch (error) { if (error.code === 'EEXIST') fail(`another batch owns ${runnerLock}`); throw error; }
  await lock.writeFile(`${JSON.stringify({ pid: process.pid, start: new Date().toISOString(), entry: prep.h012_entry, test: prep.test_index })}\n`);
  const context = executionContext(), began = Date.now();
  const deadline = setTimeout(() => { try { process.kill(process.pid, 'SIGTERM'); } catch {} },
    Math.max(1_000, budgetMinutes * 60_000 - 298_000));
  const status = async command => new Promise((resolveResult, reject) => {
    const child = spawn(command[0], command.slice(1), { stdio: 'ignore' });
    child.once('error', reject); child.once('exit', code => resolveResult(code));
  });
  try {
    process.chdir(plan.working_directory);
    await withProductionService(status, false, async () => {
      if (throughUpdates === 6) {
        const admissionDir = join(dirname(prep.control_options), 'admission');
        await mkdir(admissionDir, { recursive: true });
        await context.command([plan.gpu_regression_binary, 'checked_training_negatives_penalize_only_the_exact_assertion_gpu', '--ignored', '--nocapture'],
          { directory: admissionDir, name: 'checked-negative-gpu-regression', gpu: true,
            gpuEnvironment: { ...evaluationEnvironment({ eval_memory_limit_bytes: 16_000_000_000 }), DRE_TEST_GPU: '1' } });
      }
      const arms = [];
      for (const arm of ['control', 'treatment']) {
        context.check();
        const armDir = join(dirname(prep.control_options), arm), actionOptions = arm === 'control' ? prep.control_options : prep.treatment_options;
        const initialBundle = arm === 'control' ? prep.control_bundle : prep.treatment_bundle;
        assert(await hashFile(join(initialBundle.path, 'manifest.json')) === initialBundle.manifest_sha256, `${arm}: initial bundle manifest changed`);
        const latest = join(armDir, 'latest'), snapshotsDir = join(armDir, 'snapshots');
        await mkdir(snapshotsDir, { recursive: true });
        const initial = await verifiedProbeBundle(initialBundle.path, initialBundle.manifest_sha256);
        assert(initial.state.loader === null, `${arm}: explicit initial loader reset was lost`);
        try { await stat(latest); }
        catch (error) {
          if (error.code !== 'ENOENT') throw error;
          await cp(initialBundle.path, latest, { recursive: true, dereference: true, errorOnExist: true, force: false });
        }
        await chmod(latest, (await stat(latest)).mode | 0o200);
        const target = initial.state.next_step + throughUpdates, current = await verifiedProbeBundle(latest);
        assert(current.state.next_step >= initial.state.next_step && current.state.next_step <= target
          && (throughUpdates === 6 || current.state.next_step >= initial.state.next_step + 6),
          `${arm}: resumed latest lies outside the registered prefix/full adaptation window`);
        const optionsPath = join(armDir, 'options.json'), rawOptions = await readFile(actionOptions, 'utf8');
        const options = probeOptions(rawOptions, {}, armDir);
        try {
          const existing = await readFile(optionsPath, 'utf8');
          assert(existing === options, `${arm}: resume options differ from the frozen prepared arm options`);
        } catch (error) {
          if (error.code !== 'ENOENT') throw error;
          await writeFile(optionsPath, options, { flag: 'wx' });
        }
        const expectedRunSteps = prep.expected_checkpoint_steps.filter(step => step <= target);
        const snapshotList = [], remainingSteps = expectedRunSteps.slice(1), captured = new Set();
        for (const step of expectedRunSteps) {
          const snapshot = join(snapshotsDir, `step-${step}`);
          try {
            const saved = await verifiedProbeBundle(snapshot);
            assert(saved.state.next_step === step, `${arm}: existing snapshot path has the wrong update step`);
            snapshotList.push(snapshot);
            if (step !== initial.state.next_step) captured.add(step);
          } catch (error) {
            if (error.code !== 'ENOENT') throw error;
            if (step === initial.state.next_step) {
              await cp(initialBundle.path, snapshot, { recursive: true, dereference: true, errorOnExist: true, force: false });
              await verifiedProbeBundle(snapshot, initialBundle.manifest_sha256); await setReadonly(snapshot);
              snapshotList.push(snapshot);
            }
          }
        }
        const captureReady = async () => {
          if (remainingSteps.every(step => captured.has(step))) return;
          const now = parseTrainingJSON(await readFile(join(latest, 'resume.json'), 'utf8'));
          for (const step of remainingSteps) {
            if (captured.has(step)) continue;
            if (now.next_step > step) fail(`${arm}: missed registered snapshot step ${step}; latest is ${now.next_step}`);
            if (now.next_step === step) {
              const snapshot = join(snapshotsDir, `step-${step}`);
              const saved = await captureSnapshot(latest, snapshot, step);
              snapshotList.push(snapshot); captured.add(step);
              assert(saved.step === step, `${arm}: snapshot copy step mismatch`);
            }
          }
        };
        const action = { kind: 'train_probe', prod_train: plan.prod_train, options: actionOptions, updates: throughUpdates,
          guard_resumes: { max_restarts: plan.max_restarts } };
        const guardPath = join(armDir, 'guard-resumes.json');
        const priorGuard = await readFile(guardPath, 'utf8').then(JSON.parse).catch(error => {
          if (error.code === 'ENOENT') return [];
          throw error;
        });
        const usedRestarts = priorGuard.filter(row => row.resumed).length;
        assert(current.state.next_step === target || usedRestarts < plan.max_restarts,
          `${arm}: cumulative native guard restart allowance exhausted`);
        action.guard_resumes.max_restarts = Math.max(1, plan.max_restarts - usedRestarts);
        const captureContext = { ...context, command: (args, commandOptions) => context.command(
          [...args, '--stop-at-step', String(target)], { ...commandOptions,
            monitor: async () => { await captureReady(); await commandOptions.monitor(); return false; } }) };
        try {
          await trainProbeSegments({ action, probe: armDir, directory: armDir, initial: initial.state, target,
            options, optionsPath, context: captureContext, continuation: null,
            environment: trainingEnvironment({ train_memory_limit_bytes: 80_000_000_000 }) });
        } finally {
          const freshGuard = await readFile(guardPath, 'utf8').then(JSON.parse).catch(error => {
            if (error.code === 'ENOENT') return [];
            throw error;
          });
          await writeFile(guardPath, `${JSON.stringify([...priorGuard, ...freshGuard], null, 2)}\n`);
        }
        await captureReady();
        const final = await verifiedProbeBundle(latest);
        assert(final.state.next_step === target, `${arm}: did not complete exactly${throughUpdates}updates`);
        await requireNoProbeRecovery(armDir, initial.state);
        assert(captured.size === remainingSteps.length && snapshotList.length === expectedRunSteps.length,
          `${arm}: missing exact predeclared checkpoint snapshot`);
        for (const snapshot of snapshotList) await setReadonly(snapshot);
        const snapshotNames = (await readdir(snapshotsDir)).sort();
        assert(JSON.stringify(snapshotNames) === JSON.stringify(expectedRunSteps.map(step => `step-${step}`).sort()),
          `${arm}: snapshot directory contains missing/extra bundle generations`);
        arms.push({ arm, directory: armDir, latest, initial, final, snapshots: snapshotList, target });
      }
      const [control, treatment] = arms;
      const resumeFields = ['next_step', 'rng_seed', 'consumed_tokens', 'total_steps', 'learning_rate_decay', 'accumulation',
        'batch_documents', 'batch_tokens', 'packing', 'packing_policy', 'validation_identity', 'validation_per_shard'];
      for (const field of resumeFields) assert(isDeepStrictEqual(control.final.state[field], treatment.final.state[field]), `paired final resume differs: ${field}`);
      const endpointState = state => {
        const recorded_options = { ...state.recorded_options };
        delete recorded_options.checked_training_negatives;
        return { ...state, recorded_options };
      };
      assertPairedResume(textJSON(endpointState(control.final.state)), textJSON(endpointState(treatment.final.state)), {
        control: JSON.parse(await readFile(join(control.latest, 'config.json'), 'utf8')),
        treatment: JSON.parse(await readFile(join(treatment.latest, 'config.json'), 'utf8')),
      });
      const settings = state => { const { output, checked_training_negatives, ...rest } = state; return rest; };
      assert(isDeepStrictEqual(settings(control.final.state.recorded_options), settings(treatment.final.state.recorded_options)),
        'paired final options differ beyond annotation and output paths');
      const updateEvidence = await pairedUpdateEvidence(control.directory, treatment.directory, prep.initial_next_step, throughUpdates);
      const outputDir = dirname(prep.control_options);
      if (throughUpdates === 6) {
        assert(control.final.state.next_step === prep.initial_next_step + 6
          && treatment.final.state.next_step === prep.initial_next_step + 6, 'smoke prefix must complete exactly six updates per arm');
        const progress = { version: 1, kind: 'checked-negative-six-update-prefix', initial_model_sha256: prep.initial_model_sha256,
          initial_optimizer_sha256: prep.initial_optimizer_sha256, annotation_sha256: prep.annotation_sha256,
          gpu_regression_binary: plan.gpu_regression_binary, gpu_regression_sha256: gpuRegressionSha256,
          gpu_regression_test: 'checked_training_negatives_penalize_only_the_exact_assertion_gpu',
          initial_step: prep.initial_next_step, control_final_step: control.final.state.next_step,
          treatment_final_step: treatment.final.state.next_step, updates_per_arm: 6,
          paired_update_evidence: updateEvidence,
          evidence_paths: arms.flatMap(arm => [join(arm.directory, 'metrics.jsonl'), join(arm.directory, 'latest', 'resume.json'),
            join(arm.directory, 'latest', 'manifest.json'), join(arm.directory, 'options.json'), join(arm.directory, 'guard-resumes.json')]) };
        const progressDir = join(outputDir, 'admission'); await mkdir(progressDir, { recursive: true });
        const progressPath = join(progressDir, 'smoke-prefix-progress.json'), serialized = `${JSON.stringify(progress, null, 2)}\n`;
        try { await writeFile(progressPath, serialized, { flag: 'wx' }); }
        catch (error) {
          if (error.code !== 'EEXIST' || !isDeepStrictEqual(JSON.parse(await readFile(progressPath, 'utf8')), progress)) throw error;
        }
        console.log(JSON.stringify({ smoke_prefix: progressPath, updates_per_arm: 6, paired_update_evidence: updateEvidence }));
        return;
      }
      const results = {};
      for (const arm of arms) {
        const mean = join(outputDir, arm.arm, 'mean');
        await (async () => { try { await stat(mean); fail(`${arm.arm} mean bundle destination already exists`); } catch (error) { if (error.code !== 'ENOENT') throw error; } })();
        await context.command([plan.average_weights, mean, ...arm.snapshots], { directory: arm.directory, name: 'average', gpu: false });
        const meanManifest = JSON.parse(await readFile(join(mean, 'manifest.json'), 'utf8'));
        assert(meanManifest.ablation_switches?.joint_samples === '16', `${arm.arm}: mean bundle does not pin16 inference draws`);
        const expected = await hashFile(join(mean, 'model.bpk'));
        const report = join(arm.directory, 'native216.json');
        const evalArgs = [plan.eval_modes, '--bundle', mean, '--output', report, '--documents', '216', '--modes', 'proposed',
          '--prepared-root', plan.original_prepared_root, '--bootstrap', '200', '--bootstrap-seed', '20261016', '--threads', '1'];
        await context.command(evalArgs, { directory: arm.directory, name: 'eval', gpu: true,
          gpuEnvironment: evaluationEnvironment({ eval_memory_limit_bytes: 16_000_000_000 }) });
        const reportValue = JSON.parse(await readFile(report, 'utf8'));
        assert(reportValue.model_sha256 === expected && reportValue.cohort?.records?.length === 216
          && reportValue.cohort.split === 'validation' && reportValue.cohort.test_splits_opened === false
          && reportValue.cohort.checked_diagnostics === false && reportValue.bootstrap?.samples === 200
          && reportValue.bootstrap?.seed === 20261016 && reportValue.latency?.threads === 1
          && reportValue.manifest?.ablation_switches?.joint_samples === '16',
        `${arm.arm}: evaluator/model/sampling settings differ from the frozen native216 protocol`);
        const checkpointEvidence = [];
        for (const bundle of arm.snapshots) {
          const saved = await verifiedProbeBundle(bundle);
          checkpointEvidence.push({ step: saved.state.next_step, bundle, manifest_sha256: saved.manifest_sha256,
            model_sha256: await hashFile(join(bundle, 'model.bpk')), optimizer_sha256: await hashFile(join(bundle, 'optimizer.bpk')) });
        }
        const sidecar = `${report}.proposed-tuples.json`;
        await stat(sidecar);
        results[arm.arm] = { mean_bundle: mean, mean_manifest_sha256: await hashFile(join(mean, 'manifest.json')),
          model_sha256: expected, report, report_sha256: await hashFile(report), sidecar,
          sidecar_sha256: await hashFile(sidecar), evaluator_sha256: reportValue.evaluator_sha256,
          cohort_sha256: reportValue.cohort.sha256, checkpoints: checkpointEvidence };
      }
      assert(results.control.evaluator_sha256 === results.treatment.evaluator_sha256
        && results.control.cohort_sha256 === results.treatment.cohort_sha256, 'paired mean evaluations differ in evaluator/cohort');
      for (const [key, digest] of Object.entries(binaryHashes)) assert(await hashFile(plan[key]) === digest,
        `build output changed during paired run: ${key}`);
      const runResult = { version: 1, kind: 'checked-negative-comparison-run', updates: TARGET_UPDATES,
        checkpoint_steps: prep.expected_checkpoint_steps, smoke_manifest: smokePath,
        smoke_manifest_sha256: smokeSha256, initial_model_sha256: prep.initial_model_sha256,
        initial_optimizer_sha256: prep.initial_optimizer_sha256, annotation_source_model_sha256: H011_ANNOTATION_MODEL,
        binary_sha256: binaryHashes, mini_corpus: prep.mini_corpus,
        paired_update_evidence: updateEvidence, arms: results };
      await writeFile(join(outputDir, 'comparison-run.json'), `${JSON.stringify(runResult, null, 2)}\n`, { flag: 'wx' });
      console.log(JSON.stringify({ run: join(outputDir, 'comparison-run.json'), updates_per_arm: 52,
        checkpoints_per_arm: prep.expected_checkpoint_steps, reports: Object.fromEntries(Object.entries(results).map(([arm, row]) => [arm, row.report])) }));
    }, (start, end) => appendFile(budgetPath, `${JSON.stringify({ start: new Date(start).toISOString(), end: new Date(end).toISOString(),
      minutes: (end - start) / 60_000, entries: [{ entry: prep.h012_entry, test: prep.test_index }],
      purpose: 'H012 paired checked-negative training, checkpoint averaging and native216 evaluation; elapsed time charged conservatively' })}\n`));
  } finally {
    clearTimeout(deadline); context.close(); await lock.close(); await rm(runnerLock);
    const elapsed = (Date.now() - began) / 60_000;
    if (elapsed > budgetMinutes) fail(`comparison exceeded its registered ${budgetMinutes}-minute pause`);
  }
}
if (import.meta.main) {
  const options = parseArgs(process.argv.slice(2));
  const planPath = resolve(options['--plan']);
  readFile(planPath, 'utf8').then(JSON.parse).then(plan => options.command === 'prepare'
    ? prepare(plan)
    : run({ ...plan, through_updates: Number(options['--through-updates'] ?? plan.through_updates ?? 6),
      execute: options['--execute'] ?? 'no' }, planPath))
    .catch(error => { console.error(`run-checked-negative-comparison: ${error.message}`); process.exitCode = 1; });
}
