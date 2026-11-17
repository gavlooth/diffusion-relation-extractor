#!/usr/bin/env bun
// Run only while the checkpoint writer is stopped. No tensors, clocks or loader state change.
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { readFile, open, rename, unlink } from 'node:fs/promises';
import { resolve, join, basename } from 'node:path';
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
async function fileHash(path) {
  const digest = createHash('sha256');
  for await (const bytes of createReadStream(path)) digest.update(bytes);
  return digest.digest('hex');
}
export function retireConfig(config) {
  if (config.model !== 'multilingual_semantic_relation_gaussian_soft_diffusion_z16_v11') throw new Error('Expected native Gaussian v11 config');
  for (const key of ['pointer_loss_weight', 'empty_loss_weight']) {
    if (config.train?.[key] !== 1) throw new Error(`Expected unit ${key}; refusing a policy change`);
  }
  const result = structuredClone(config);
  delete result.train.pointer_loss_weight;
  delete result.train.empty_loss_weight;
  return result;
}
export async function retireBundle(root) {
  const manifestPath = join(root, 'manifest.json');
  const original = await readFile(manifestPath);
  const manifest = JSON.parse(original);
  if (manifest.format !== 'dre-triplet-checkpoint-bundle-1') throw new Error('Unexpected bundle format');
  const names = new Set();
  for (const row of manifest.files) {
    if (basename(row.file) !== row.file || names.has(row.file)) throw new Error('Unsafe or duplicate bundle member');
    names.add(row.file);
    if (await fileHash(join(root, row.file)) !== row.sha256) throw new Error(`Checksum differs: ${row.file}`);
  }
  const entry = manifest.files.find(row => row.file === 'config.json');
  if (!entry) throw new Error('Missing config member');
  const config = retireConfig(JSON.parse(await readFile(join(root, 'config.json'), 'utf8')));
  const bytes = Buffer.from(JSON.stringify(config, null, 2) + '\n');
  entry.sha256 = hash(bytes);
  const staged = [];
  try {
    for (const [name, content] of [['config.json', bytes], ['manifest.json', Buffer.from(JSON.stringify(manifest, null, 2) + '\n')]]) {
      const path = join(root, `${name}.retiring-${process.pid}`);
      const file = await open(path, 'wx');
      staged.push([path, join(root, name)]);
      try { await file.writeFile(content); await file.sync(); } finally { await file.close(); }
    }
    if (!(await readFile(manifestPath)).equals(original)) throw new Error('Checkpoint changed during retirement');
    for (const [source, target] of staged) await rename(source, target);
    const directory = await open(root, 'r');
    try { await directory.sync(); } finally { await directory.close(); }
  } finally {
    for (const [path] of staged) await unlink(path).catch(error => { if (error.code !== 'ENOENT') throw error; });
  }
  return { bundle: root, optimizer_steps: manifest.optimizer_steps, config_sha256: entry.sha256, manifest_sha256: await fileHash(manifestPath) };
}
if (import.meta.main) {
  if (process.argv.length !== 3) throw new Error('Usage: retire-unused-loss-weights.mjs STOPPED_BUNDLE');
  console.log(JSON.stringify(await retireBundle(resolve(process.argv[2]))));
}
