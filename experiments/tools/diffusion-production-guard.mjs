#!/usr/bin/env bun
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { lstat, readFile, readdir, readlink, realpath } from 'node:fs/promises';
import { isAbsolute, join, relative, resolve } from 'node:path';
import { checkpointIdentity } from './scheduled-diffusion.mjs';

const fail = message => { throw new Error(message); };
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const hex = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value);
const objectId = value => typeof value === 'string' && /^[a-f0-9]{40}$/.test(value);
async function fileHash(path) {
  const digest = createHash('sha256');
  for await (const bytes of createReadStream(path)) digest.update(bytes);
  return digest.digest('hex');
}
async function regular(path) {
  if (!isAbsolute(path) || await realpath(path) !== path || !(await lstat(path)).isFile()) fail(`Expected a direct regular file: ${path}`);
  return path;
}
async function member(root, name) {
  if (typeof name !== 'string' || isAbsolute(name) || !name || name.split('/').some(part => !part || part === '.' || part === '..')) fail('Unsafe source member');
  const path = join(root, name);
  if (relative(root, path).startsWith('..')) fail('Source member outside checkout');
  return regular(path);
}

// The expected receipt hash is written into the one active unit's ExecCondition.
// The receipt describes current build/options bindings, never a second implementation.
export async function verifyReceipt(receiptPath, expectedSha256) {
  if (!hex(expectedSha256)) fail('Expected receipt SHA256 is required');
  const bytes = await readFile(await regular(receiptPath));
  if (sha(bytes) !== expectedSha256) fail('Deployment receipt bytes changed');
  const receipt = JSON.parse(bytes);
  if (receipt.format !== 'gaussian-soft-diffusion-deployment-v1' || !objectId(receipt.commit) || !objectId(receipt.tree)
      || receipt.rollback_base !== 'e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d' || receipt.rollback_tip !== receipt.commit)
    fail('Invalid current source or commit-differential identity');
  const sourceRoot = receipt.source;
  if (!isAbsolute(sourceRoot) || await realpath(sourceRoot) !== sourceRoot) fail('Source checkout must be an absolute direct directory');
  if (!Array.isArray(receipt.members) || receipt.members.length === 0) fail('Missing committed source inventory');
  const names = new Set();
  for (const row of receipt.members) {
    if (!hex(row.sha256) || names.has(row.file)) fail('Invalid or duplicate source member');
    names.add(row.file);
    if (await fileHash(await member(sourceRoot, row.file)) !== row.sha256) fail(`Source member changed: ${row.file}`);
  }
  for (const required of ['rust/Cargo.lock', 'rust/Cargo.toml', 'rust/src/config.rs', 'rust/crates/dre-relations/src/diffusion_process.rs',
    'experiments/tools/diffusion-production-guard.mjs', 'experiments/tools/scheduled-diffusion.mjs'])
    if (!names.has(required)) fail(`Missing current source member: ${required}`);
  if (!Array.isArray(receipt.build?.command) || !['--locked','--release','cuda'].every(value => receipt.build.command.includes(value))
      || receipt.build.code !== 0 || receipt.build.commit !== receipt.commit || receipt.build.tree !== receipt.tree
      || receipt.build.cwd !== join(sourceRoot, 'rust') || !Number.isFinite(receipt.build.seconds) || receipt.build.seconds < 0)
    fail('Missing successful exact-source CUDA release build receipt');
  const binaries = receipt.binaries;
  for (const name of ['prod_train', 'migrate_soft_diffusion', 'eval_modes']) {
    const row = binaries?.[name];
    if (!hex(row?.sha256) || await fileHash(await regular(row.path)) !== row.sha256) fail(`Current executable changed: ${name}`);
  }
  if (!hex(receipt.options?.sha256) || await fileHash(await regular(receipt.options.path)) !== receipt.options.sha256) fail('Training options changed');
  const options = JSON.parse(await readFile(receipt.options.path, 'utf8'));
  if (!isAbsolute(receipt.output) || await realpath(receipt.output) !== receipt.output
      || resolve(options.output) !== receipt.output || receipt.bundle !== join(receipt.output, 'latest'))
    fail('Training output/bundle binding differs');
  const original = receipt.original_checkpoint;
  if (!isAbsolute(original?.path) || await realpath(original.path) !== original.path || !hex(original.manifest_sha256)
      || await fileHash(await regular(join(original.path, 'manifest.json'))) !== original.manifest_sha256)
    fail('Original pre-migration checkpoint manifest changed');
  const separation = relative(original.path, receipt.output);
  if (receipt.output === resolve(original.path, '..') || !(separation === '..' || separation.startsWith('../')))
    fail('Current run must not overwrite original checkpoint');
  const manifest = JSON.parse(await readFile(await regular(join(receipt.bundle, 'manifest.json')), 'utf8'));
  const resume = JSON.parse(await readFile(await regular(join(receipt.bundle, 'resume.json')), 'utf8'));
  checkpointIdentity(manifest, 12, resume);
  if (options.train_indefinitely !== true) fail('Current service must retain indefinite training');
  return receipt;
}

async function requireIdle(receipt) {
  const child = Bun.spawn(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], { stdout: 'pipe', stderr: 'pipe' });
  const [output, error, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  if (code !== 0 || output.trim()) fail(`GPU is not idle before service start: ${output}${error}`);
  if (!Array.isArray(receipt.previous_executables) || receipt.previous_executables.some(path => !isAbsolute(path))) fail('Invalid previous executable inventory');
  for (const entry of await readdir('/proc')) {
    if (!/^\d+$/.test(entry)) continue;
    try {
      const path = await readlink(`/proc/${entry}/exe`);
      if (receipt.previous_executables.some(previous => path === previous || path === `${previous} (deleted)`)) fail('Previous trainer executable remains running');
    } catch (error) { if (!['ENOENT', 'EACCES', 'ESRCH'].includes(error.code)) throw error; }
  }
}
export async function main(args = process.argv.slice(2)) {
  if (args.length !== 2 && !(args.length === 3 && args[2] === '--verify-only')) fail('Usage: diffusion-production-guard.mjs RECEIPT EXPECTED_SHA256 [--verify-only]');
  const receipt = await verifyReceipt(args[0], args[1]);
  if (args.length === 2) await requireIdle(receipt);
  console.log('GUARD_OK');
}
if (import.meta.main) main().catch(error => { console.error(`diffusion-production-guard: ${error.message}`); process.exitCode = 1; });
