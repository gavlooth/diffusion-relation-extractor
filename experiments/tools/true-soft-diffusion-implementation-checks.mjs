#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { lstat, mkdir, readFile, realpath, writeFile } from 'node:fs/promises';
import { isAbsolute, relative, resolve, dirname } from 'node:path';
import { verifyCudaBuildReceipt } from './cuda-build-receipt.mjs';

const root = resolve(import.meta.dir, '../..');
const args = process.argv.slice(2);
const entry = args.includes('--entry') ? args[args.indexOf('--entry') + 1] : 'H034';
if (!['H034', 'H035', 'H037'].includes(entry)) throw new Error('Unknown registered entry');
const planPath = resolve(root, `experiments/results/${entry}-check-plan.json`);
const plan = JSON.parse(await readFile(planPath, 'utf8'));
const registration = JSON.parse(await readFile(resolve(root, `experiments/ledger/${plan.entry}.json`), 'utf8'));
if (registration.review?.status !== 'approved' || ['withdrawn', 'killed'].includes(registration.status))
  throw new Error('Required prospective independent review is not approved');
const tier = args[args.indexOf('--tier') + 1];
const selected = args.includes('--check') ? args[args.indexOf('--check') + 1] : undefined;
if (!['cpu', 'device', 'native', 'authentic'].includes(tier) || !Array.isArray(plan[tier]))
  throw new Error('Use a registered --tier cpu|device|native|authentic [--entry H034|H035|H037] [--check NAME] [--from NAME]');
const first = args.includes('--from') ? args[args.indexOf('--from') + 1] : undefined;
const through = args.includes('--through') ? args[args.indexOf('--through') + 1] : undefined;
const end = through === undefined ? plan[tier].length : plan[tier].findIndex(([, name]) => name === through) + 1;
if (end <= 0) throw new Error('Unknown registered last check');
const continueAfterFailure = args.includes('--continue-after-failure');
if (continueAfterFailure && tier !== 'cpu') throw new Error('Failure census is only for CPU admission');
const requestedDeadline = args.includes('--timeout-seconds') ? Number(args[args.indexOf('--timeout-seconds') + 1]) : undefined;
if (requestedDeadline !== undefined && (!Number.isFinite(requestedDeadline) || requestedDeadline <= 0))
  throw new Error('Test deadline must be a positive number of seconds');
const compilerArtifacts = args.includes('--compiler-artifacts') ? args[args.indexOf('--compiler-artifacts') + 1] : undefined;
if (compilerArtifacts !== undefined && !isAbsolute(compilerArtifacts)) throw new Error('--compiler-artifacts requires an absolute Cargo JSON inventory from the completed build');
const buildReceiptPath = args.includes('--build-receipt') ? args[args.indexOf('--build-receipt') + 1] : undefined;
if (entry === 'H037' && (!compilerArtifacts || !buildReceiptPath || !isAbsolute(buildReceiptPath)))
  throw new Error('H037 requires --compiler-artifacts and --build-receipt from the exact completed CUDA build');
const registeredDeadline = tier === 'cpu' ? 120 : tier === 'device' ? 900 : 1800;
if (entry === 'H037' && requestedDeadline !== undefined && requestedDeadline !== registeredDeadline)
  throw new Error('H037 deadline must equal its registered per-tier deadline');
const start = first === undefined ? 0 : plan[tier].findIndex(([, name]) => name === first);
if (start < 0) throw new Error('Unknown registered starting check');
const checks = plan[tier].slice(start, end).filter(([, name]) => selected === undefined || name === selected);
if (!checks.length) throw new Error('No registered check selected');
const backend = args.includes('--backend') ? args[args.indexOf('--backend') + 1] : 'vulkan';
if (!['cuda', 'vulkan'].includes(backend)) throw new Error('Use --backend cuda|vulkan');
const requestedArtifacts = args.includes('--artifacts') ? args[args.indexOf('--artifacts') + 1] : resolve(root, 'experiments/results');
if (!requestedArtifacts || !isAbsolute(requestedArtifacts)) throw new Error('--artifacts must be an absolute directory');
await mkdir(requestedArtifacts, { recursive: true });
const artifactRoot = await realpath(requestedArtifacts);
function inside(directory, path) {
  const rel = relative(directory, path);
  return rel !== '' && rel !== '..' && !rel.startsWith('../') && !isAbsolute(rel);
}
async function artifactPath(path) {
  const candidate = resolve(artifactRoot, path);
  if (!inside(artifactRoot, candidate)) throw new Error(`Path must stay inside --artifacts: ${path}`);
  // Resolve the existing parent and any existing leaf so symlinks cannot escape the artifact root.
  const parent = await realpath(dirname(candidate));
  if (parent !== artifactRoot && !inside(artifactRoot, parent)) throw new Error(`Artifact parent escapes --artifacts: ${path}`);
  try {
    await lstat(candidate);
    const existing = await realpath(candidate);
    if (!inside(artifactRoot, existing)) throw new Error(`Artifact escapes --artifacts: ${path}`);
    return existing;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    // Reject dangling symlinks rather than following them on a subsequent write.
    try { await lstat(candidate); throw new Error(`Dangling artifact path: ${path}`); }
    catch (missing) { if (missing.code !== 'ENOENT') throw missing; }
    return resolve(parent, candidate.slice(dirname(candidate).length + 1));
  }
}
const target = resolve(process.env.CARGO_TARGET_DIR ?? resolve(artifactRoot, 'target'));
let targetAncestor = target;
for (;;) {
  try { await lstat(targetAncestor); break; }
  catch (error) {
    if (error.code !== 'ENOENT') throw error;
    const parent = dirname(targetAncestor);
    if (parent === targetAncestor) throw error;
    targetAncestor = parent;
  }
}
const canonicalTarget = resolve(await realpath(targetAncestor), relative(targetAncestor, target));
const canonicalRoot = await realpath(root);
if (artifactRoot !== canonicalRoot && !inside(canonicalRoot, artifactRoot) &&
    (canonicalTarget === canonicalRoot || inside(canonicalRoot, canonicalTarget)))
  throw new Error('External artifacts require CARGO_TARGET_DIR outside the source checkout');
const logs = await artifactPath('logs');
await mkdir(logs, { recursive: true });
const resultPath = await artifactPath(args.includes('--results') ? args[args.indexOf('--results') + 1] : `${entry}-implementation-checks.json`);
let results;
try { results = JSON.parse(await readFile(resultPath, 'utf8')); }
catch (error) { if (error.code !== 'ENOENT') throw error; results = { entry: plan.entry, attempts: [], overall: 'NOT_RUN' }; }
async function hash(path) {
  const digest = createHash('sha256');
  for await (const chunk of createReadStream(path)) digest.update(chunk);
  return digest.digest('hex');
}
const sources = ['Cargo.lock', 'crates/dre-relations/src/diffusion_process.rs', 'crates/dre-relations/src/field_state.rs',
  'crates/dre-relations/src/gpu_diffusion_noise.rs', 'crates/dre-relations/src/triplet_head.rs',
  'crates/dre-relations/src/triplet_completion.rs', 'crates/dre-relations/src/joint_circuit.rs',
  'crates/dre-relations/src/gpu_sampling.rs', 'crates/dre-relations/src/gpu_byte_evidence.rs',
  'crates/dre-relations/src/circuit_byte_condition.rs', 'crates/dre-relations/src/byte_contraction.rs',
  'crates/dre-relations/src/joint_circuit_shared_root_tests.rs',
  'crates/dre-relations/src/circuit_document_sum.rs',
  'src/train/production_triplet.rs', 'src/train/production_gold_likelihood.rs',
  'src/train/checkpoint_conversion.rs', 'src/train/checkpoint_conversion_tests.rs',
  'src/train/production_diffusion_smoke_tests.rs', 'src/extract.rs', 'src/eval/diffusion.rs',
  'src/eval/production_validation.rs', 'src/extract/steps.rs', 'src/config.rs', ...(plan.extra_sources ?? []), ...(plan.required_build_members ?? [])];
const verifiedBuild = entry === 'H037' ? await verifyCudaBuildReceipt(buildReceiptPath, root, compilerArtifacts) : undefined;
async function requirePriorAdmission() {
  if (entry === 'H037') {
    const proofPath = resolve(root, 'experiments/results/H036-reference-checks.json');
    if (await hash(proofPath) !== plan.mathematical_prior?.sha256) throw new Error('H036 mathematical proof receipt changed');
    const proof = JSON.parse(await readFile(proofPath, 'utf8'));
    if (proof.overall !== 'PASS' || proof.test_runner_exit_code !== 0 || proof.checks?.length !== 9 || proof.checks.some(row => row.status !== 'PASS'))
      throw new Error('H037 requires the complete approved H036 FP64 mathematical proof');
    if (Object.keys(proof.sources ?? {}).length !== 5) throw new Error('H036 mathematical source inventory is incomplete');
    for (const [file, expected] of Object.entries(proof.sources ?? {}))
      if (expected !== await hash(resolve(root, 'experiments/tools', file))) throw new Error(`H036 source changed: ${file}`);
    const priorTiers = tier === 'cpu' ? [] : tier === 'device' ? ['cpu'] : tier === 'native' ? ['cpu', 'device'] : ['cpu', 'device', 'native'];
    const currentPlan = await hash(planPath);
    for (const previous of priorTiers) for (const [pkg, name] of plan[previous]) {
      const attempt = results.attempts.findLast(row => row.tier === previous && row.package === pkg && row.name === name);
      if (attempt?.status !== 'PASS' || attempt.planSha256 !== currentPlan || attempt.counts?.passed !== 1 || attempt.counts.failed !== 0 || attempt.counts.ignored !== 0)
        throw new Error(`H037 prerequisite did not pass exactly once: ${name}`);
      if (attempt.buildReceiptSha256 !== verifiedBuild.sha256)
        throw new Error(`H037 prerequisite does not belong to the exact successful build: ${name}`);
      if (previous !== 'cpu' && (attempt.backend !== 'cuda' || attempt.cudaCoreFeature !== true))
        throw new Error(`H037 prerequisite lacks actual CUDA evidence: ${name}`);
      for (const source of sources) if (attempt.sources?.[source] !== await hash(resolve(root, source)))
        throw new Error(`H037 prerequisite source changed: ${name}: ${source}`);
    }
    return;
  }
  if (entry !== 'H035') return;
  const priorPlanPath = resolve(root, 'experiments/results/H034-check-plan.json');
  const priorPlan = JSON.parse(await readFile(priorPlanPath, 'utf8'));
  const prior = JSON.parse(await readFile(await artifactPath('H034-implementation-checks.json'), 'utf8'));
  const admission = prior.admission;
  if (prior.overall !== 'PASS' || !admission || admission.planSha256 !== await hash(priorPlanPath))
    throw new Error('H035 requires complete, compatible H034 admission before compilation or device execution');
  for (const source of sources) {
    if (admission.sources?.[source] !== await hash(resolve(root, source)))
      throw new Error(`H034 admission does not cover current source: ${source}`);
  }
  for (const requiredTier of ['cpu', 'device', 'native']) {
    for (const [pkg, name] of priorPlan[requiredTier]) {
      const accepted = admission.checks?.find(row => row.tier === requiredTier && row.package === pkg && row.name === name);
      const evidencePath = accepted?.resultsPath ? await artifactPath(accepted.resultsPath) : undefined;
      if (evidencePath && accepted.resultsSha256 !== await hash(evidencePath))
        throw new Error(`Required evidence file changed: ${name}`);
      const evidence = evidencePath ? JSON.parse(await readFile(evidencePath, 'utf8')) : prior;
      const attempt = evidence.attempts[accepted?.attemptIndex];
      const referencePlan = accepted?.planSha256 ?? admission.planSha256;
      if (![admission.planSha256, ...(priorPlan.compatible_prior_plan_sha256 ?? [])].includes(referencePlan))
        throw new Error(`Unregistered prior plan compatibility: ${name}`);
      if (!attempt || attempt.status !== 'PASS' || attempt.name !== name || attempt.package !== pkg ||
          attempt.tier !== requiredTier || attempt.counts?.passed !== 1 || attempt.counts?.failed !== 0 ||
          attempt.counts?.ignored !== 0 || attempt.planSha256 !== referencePlan ||
          attempt.executableSha256 !== accepted.executableSha256 || !accepted.compatibility)
        throw new Error(`H034 required check lacks compatible exact-execution evidence: ${name}`);
      if (requiredTier !== 'cpu' && (attempt.backend !== 'cuda' || attempt.cudaCoreFeature !== true))
        throw new Error(`H034 required check lacks CUDA execution evidence: ${name}`);
    }
  }
  for (const name of ['migrate_soft_diffusion', 'prod_train', 'extract']) {
    const executable = admission.executables?.find(row => row.name === name);
    if (executable?.status !== 'PASS' || !executable.command || !executable.evidence ||
        executable.evidenceSha256 !== await hash(await artifactPath(executable.evidence)) ||
        executable.binarySha256 !== await hash(executable.binary))
      throw new Error(`H034 actual executable evidence is absent or changed: ${name}`);
  }
}
await requirePriorAdmission();
async function run(command, environment, deadlineSeconds) {
  console.log(`$ ${command.join(' ')}`);
  const child = Bun.spawn(command, { cwd: root, env: { ...process.env, CARGO_TARGET_DIR: target, ...environment }, stdout: 'pipe', stderr: 'pipe' });
  let timedOut = false;
  const timer = deadlineSeconds === undefined ? undefined : setTimeout(() => {
    timedOut = true; child.kill('SIGKILL');
  }, deadlineSeconds * 1000);
  const collect = async (stream, output) => {
    const decoder = new TextDecoder(); let text = '';
    for await (const bytes of stream) { const chunk = decoder.decode(bytes, { stream: true }); text += chunk; output.write(chunk); }
    const tail = decoder.decode(); text += tail; output.write(tail); return text;
  };
  const [stdout, stderr, code] = await Promise.all([collect(child.stdout, process.stdout), collect(child.stderr, process.stderr), child.exited]);
  clearTimeout(timer);
  return { command, code, stdout, stderr, timedOut };
}
async function smokeOutput(variable) {
  const requested = process.env[variable];
  if (!requested || !isAbsolute(requested)) throw new Error(`${variable} must name a new absolute smoke output`);
  const smoke = await artifactPath('smoke');
  await mkdir(smoke, { recursive: true });
  const destination = await artifactPath(requested);
  if (!inside(smoke, destination)) throw new Error(`${variable} must stay inside --artifacts/smoke`);
  return destination;
}
async function frozenSource() {
  const configured = process.env.DRE_FROZEN_V9_BUNDLE ??
    (backend === 'cuda' ? plan.authentic_source?.remote_immutable_path : plan.authentic_source?.path);
  if (!configured) throw new Error(`No ${backend} frozen source configured in plan or DRE_FROZEN_V9_BUNDLE`);
  const source = resolve(root, configured);
  if (await hash(resolve(source, 'manifest.json')) !== plan.authentic_source.manifest_sha256)
    throw new Error('Frozen source manifest hash does not match the registered source');
  return source;
}
const prepared = new Map();
let failed = false;
for (const [pkg, name] of checks) {
  const started = performance.now();
  const record = { tier, package: pkg, name, backend, cudaCoreFeature: null, status: 'FAIL', timestamp: new Date().toISOString(), sources: {},
    ...(verifiedBuild ? { buildReceiptPath, buildReceiptSha256: verifiedBuild.sha256,
      buildCommit: verifiedBuild.receipt.source.commit, buildTree: verifiedBuild.receipt.source.tree } : {}) };
  for (const source of sources) record.sources[source] = await hash(resolve(root, source));
  record.planSha256 = await hash(planPath);
  try {
    if (!prepared.has(pkg)) {
      const packages = backend === 'cuda' ? [...new Set(['diffusion-relation-extractor', pkg])] : [pkg];
      const command = ['cargo', 'test', ...packages.flatMap(name => ['-p', name]),
        ...(backend === 'cuda' ? ['--release', '--features', 'cuda'] : []), '--lib', '--no-run', '--message-format=json'];
      const compile = compilerArtifacts
        ? { command: ['prebuilt Cargo compiler-artifact inventory', compilerArtifacts], code: 0,
          stdout: await readFile(compilerArtifacts, 'utf8'), stderr: '', compilerArtifactsSha256: await hash(compilerArtifacts) }
        : await run(command, {});
      record.compile = compile;
      if (compile.code) throw new Error(`Test executable compilation failed (${compile.code})`);
      const rows = compile.stdout.split('\n').flatMap(line => {
        try { const row = JSON.parse(line); return row.reason === 'compiler-artifact' ? [row] : []; }
        catch { return []; }
      });
      const coreArtifacts = rows.filter(row => row.target?.name === 'dre_core' && row.target?.kind?.includes('lib'));
      const cudaCoreFeature = coreArtifacts.some(row => row.features?.includes('cuda'));
      record.cudaCoreFeature = cudaCoreFeature;
      if (backend === 'cuda' && !cudaCoreFeature)
        throw new Error('CUDA test requires observed dre_core compiler artifact with cuda feature');
      const artifacts = rows.filter(row => row.target?.name === pkg.replaceAll('-', '_') && row.profile?.test && row.executable);
      if (artifacts.length !== 1) throw new Error(`Expected one ${pkg} test executable, found ${artifacts.length}`);
      const executable = artifacts[0].executable;
      const listing = await run([executable, '--list', '--format=terse'], {});
      if (listing.code) throw new Error('Test inventory listing failed');
      prepared.set(pkg, { executable, listing: listing.stdout, sha256: await hash(executable), cudaCoreFeature });
    }
    const binary = prepared.get(pkg);
    record.cudaCoreFeature = binary.cudaCoreFeature;
    const matches = binary.listing.split('\n').filter(line => line.endsWith(': test'))
      .map(line => line.slice(0, -6)).filter(full => full === name || full.endsWith(`::${name}`));
    if (matches.length !== 1) throw new Error(`Expected one registered test named ${name}, found ${matches.length}`);
    record.executable = binary.executable; record.executableSha256 = binary.sha256; record.fullName = matches[0];
    const environment = tier === 'cpu' ? {} : { DRE_TEST_GPU: '1' };
    if (tier === 'native' || tier === 'authentic') {
      const variable = tier === 'native' ? 'DRE_SMOKE_OUTPUT' : 'DRE_FROZEN_GPU_OUTPUT';
      environment[variable] = await smokeOutput(variable);
      environment.DRE_FROZEN_V9_BUNDLE = await frozenSource();
      environment.DRE_FROZEN_V9_MANIFEST_SHA256 = plan.authentic_source.manifest_sha256;
    }
    record.environment = environment;
    const command = [binary.executable, matches[0], '--exact', '--nocapture'];
    if (tier !== 'cpu') command.push('--ignored');
    await writeFile(resolve(logs, 'in-progress.json'), JSON.stringify({ ...record, command, status: 'RUNNING' }, null, 2) + '\n');
    record.deadlineSeconds = requestedDeadline ?? (entry === 'H037' ? registeredDeadline : tier === 'cpu' ? 120 : undefined);
    const executed = await run(command, environment, record.deadlineSeconds);
    record.execution = executed;
    if (executed.timedOut) {
      record.status = 'FAIL_TIMEOUT';
      throw new Error(`Admission exceeded${record.deadlineSeconds}seconds; no numerical result inferred`);
    }
    const summary = executed.stdout.match(/test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out/);
    if (!summary || executed.code || summary[1] !== 'ok' || Number(summary[2]) !== 1 || Number(summary[3]) !== 0 || Number(summary[4]) !== 0)
      throw new Error('Required assertion did not execute exactly once and pass');
    record.counts = { passed: Number(summary[2]), failed: Number(summary[3]), ignored: Number(summary[4]) };
    record.status = 'PASS';
  } catch (error) { record.error = error.stack ?? String(error); }
  record.elapsedSeconds = (performance.now() - started) / 1000;
  results.attempts.push(record);
  results.overall = 'NOT_RUN';
  await writeFile(resultPath, JSON.stringify(results, null, 2) + '\n');
  await writeFile(resolve(logs, `${String(results.attempts.length).padStart(3, '0')}-${name}.json`), JSON.stringify(record, null, 2) + '\n');
  console.log(`${record.status}: ${name}`);
  if (record.status !== 'PASS') {
    failed = true;
    if (!continueAfterFailure || !record.execution) process.exit(1);
  }
}
if (failed) { console.log('CPU census retained failures; overall admission remains incomplete.'); process.exitCode = 1; }
else console.log('Selected correctness checks passed; overall admission still requires all registered checks and executable evidence.');
