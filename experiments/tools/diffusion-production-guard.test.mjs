import { expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { mkdtemp, mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { verifyReceipt } from './diffusion-production-guard.mjs';

// File-only component fixtures, never evidence of native model loading or training.
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const base = 'e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d';
async function fixture(run) {
  const root = await mkdtemp(join(tmpdir(), 'dre-current-provenance-'));
  try {
    const source = join(root, 'source'), output = join(root, 'new-run'), original = join(root, 'original-run/latest');
    await mkdir(join(output, 'latest'), { recursive: true }); await mkdir(original, { recursive: true });
    const names = ['rust/Cargo.lock', 'rust/Cargo.toml', 'rust/src/config.rs', 'rust/crates/dre-relations/src/diffusion_process.rs',
      'experiments/tools/diffusion-production-guard.mjs', 'experiments/tools/scheduled-diffusion.mjs'];
    const members = [];
    for (const file of names) {
      const path = join(source, file); await mkdir(dirname(path), { recursive: true });
      const bytes = `component-fixture:${file}`; await writeFile(path, bytes); members.push({ file, sha256: sha(bytes) });
    }
    const binaries = {};
    for (const name of ['prod_train', 'migrate_soft_diffusion', 'eval_modes']) {
      const path = join(root, name), bytes = `component-fixture:${name}`;
      await writeFile(path, bytes); binaries[name] = { path, sha256: sha(bytes) };
    }
    const optionsPath = join(root, 'options.json');
    await writeFile(optionsPath, JSON.stringify({ output, train_indefinitely: true }));
    const originalManifest = JSON.stringify({ purpose: 'guard-component-fixture-original' });
    await writeFile(join(original, 'manifest.json'), originalManifest);
    await writeFile(join(output, 'latest/manifest.json'), JSON.stringify({ format: 'dre-triplet-checkpoint-bundle-1', phase: 2,
      optimizer_steps: 6568, files: [{ file: 'model.bpk', sha256: sha('component-model') }],
      ablation_switches: { model: 'multilingual_semantic_relation_gaussian_soft_diffusion_z16_v12',
        report_policy: 'actual_noise_calls_fixed_document_targets_first_last_v1', reverse_transitions: '12' } }));
    await writeFile(join(output, 'latest/resume.json'), JSON.stringify({ next_step: 6568 }));
    const commit = '1'.repeat(40), tree = '2'.repeat(40);
    const receipt = { format: 'gaussian-soft-diffusion-deployment-v1', commit, tree, rollback_base: base, rollback_tip: commit,
      source, members, build: { command: ['cargo', 'build', '--locked', '--release', '--features', 'cuda'],
        code: 0, commit, tree, cwd: join(source, 'rust'), seconds: 1 }, binaries,
      options: { path: optionsPath, sha256: sha(await readFile(optionsPath)) }, output, bundle: join(output, 'latest'),
      original_checkpoint: { path: original, manifest_sha256: sha(originalManifest) }, previous_executables: [] };
    const save = async () => { const bytes = JSON.stringify(receipt); const path = join(root, 'receipt.json');
      await writeFile(path, bytes); return [path, sha(bytes)]; };
    await run({ root, receipt, save });
  } finally { await rm(root, { recursive: true, force: true }); }
}

test('current receipt verifies file bindings without issuing any GPU or service command', async () => fixture(async ({ receipt, save }) => {
  expect(await verifyReceipt(...await save())).toEqual(receipt);
}));
test('receipt hash and exact commit differential cannot silently change', async () => fixture(async ({ receipt, save }) => {
  const args = await save(); await expect(verifyReceipt(args[0], 'f'.repeat(64))).rejects.toThrow('receipt bytes changed');
  receipt.rollback_tip = base; await expect(verifyReceipt(...await save())).rejects.toThrow('commit-differential');
}));
test('changed committed source or current executable fails', async () => fixture(async ({ receipt, save }) => {
  const args = await save(), source = join(receipt.source, 'rust/src/config.rs'), original = await readFile(source);
  await writeFile(source, 'changed'); await expect(verifyReceipt(...args)).rejects.toThrow('Source member changed');
  await writeFile(source, original); await writeFile(receipt.binaries.prod_train.path, 'changed');
  await expect(verifyReceipt(...args)).rejects.toThrow('Current executable changed');
}));
test('source traversal, duplicate members and symlinks fail', async () => fixture(async ({ root, receipt, save }) => {
  const member = receipt.members[0]; receipt.members.push({ ...member });
  await expect(verifyReceipt(...await save())).rejects.toThrow('duplicate'); receipt.members.pop();
  const file = member.file; member.file = '../options.json'; await expect(verifyReceipt(...await save())).rejects.toThrow('Unsafe source'); member.file = file;
  const path = join(receipt.source, file), bytes = await readFile(path); await writeFile(join(root, 'elsewhere'), bytes);
  await rm(path); await symlink(join(root, 'elsewhere'), path); await expect(verifyReceipt(...await save())).rejects.toThrow('direct regular');
}));
test('failed, non-CUDA or mismatched build receipt fails', async () => fixture(async ({ receipt, save }) => {
  receipt.build.code = 1; await expect(verifyReceipt(...await save())).rejects.toThrow('CUDA release'); receipt.build.code = 0;
  receipt.build.command = ['cargo', 'build']; await expect(verifyReceipt(...await save())).rejects.toThrow('CUDA release');
}));
test('options changes and original input mutation fail', async () => fixture(async ({ receipt, save }) => {
  const args = await save(), options = await readFile(receipt.options.path); await writeFile(receipt.options.path, '{}');
  await expect(verifyReceipt(...args)).rejects.toThrow('Training options changed'); await writeFile(receipt.options.path, options);
  await writeFile(join(receipt.original_checkpoint.path, 'manifest.json'), '{}'); await expect(verifyReceipt(...args)).rejects.toThrow('Original pre-migration');
}));
test('new trainer cannot overwrite original latest or discard indefinite mode', async () => fixture(async ({ receipt, save }) => {
  const before = { output: receipt.output, bundle: receipt.bundle };
  receipt.output = dirname(receipt.original_checkpoint.path); receipt.bundle = receipt.original_checkpoint.path;
  await writeFile(receipt.options.path, JSON.stringify({ output: receipt.output, train_indefinitely: true }));
  receipt.options.sha256 = sha(await readFile(receipt.options.path)); await expect(verifyReceipt(...await save())).rejects.toThrow('overwrite original');
  Object.assign(receipt, before); await writeFile(receipt.options.path, JSON.stringify({ output: receipt.output, train_indefinitely: false }));
  receipt.options.sha256 = sha(await readFile(receipt.options.path)); await expect(verifyReceipt(...await save())).rejects.toThrow('indefinite');
}));
test('current checkpoint must have the twelve-call identity and exact resume progress', async () => fixture(async ({ receipt, save }) => {
  const args = await save(), path = join(receipt.bundle, 'manifest.json'), manifest = JSON.parse(await readFile(path));
  manifest.ablation_switches.reverse_transitions = '4'; await writeFile(path, JSON.stringify(manifest));
  await expect(verifyReceipt(...args)).rejects.toThrow('twelve-call'); manifest.ablation_switches.reverse_transitions = '12';
  await writeFile(path, JSON.stringify(manifest)); await writeFile(join(receipt.bundle, 'resume.json'), JSON.stringify({ next_step: 6567 }));
  await expect(verifyReceipt(...args)).rejects.toThrow('optimizer step disagree');
}));
