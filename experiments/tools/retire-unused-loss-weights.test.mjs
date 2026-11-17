import { test, expect } from 'bun:test';
import { mkdtemp, writeFile, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { retireConfig, retireBundle } from './retire-unused-loss-weights.mjs';
const config = { model: 'multilingual_semantic_relation_gaussian_soft_diffusion_z16_v11', train: { pointer_loss_weight: 1, empty_loss_weight: 1, sampling_seed: 20261015 } };
test('retirement removes only inert unit weights and checksums the stopped bundle', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dre-retire-'));
  try {
    const files = [];
    for (const [file, value] of [['config.json', config], ['resume.json', { next_step: 8050, total_steps: 10000, loader: { cursor: '18446744073709551615' } }]]) {
      const bytes = JSON.stringify(value);
      await writeFile(join(root, file), bytes);
      files.push({ file, sha256: createHash('sha256').update(bytes).digest('hex') });
    }
    const resume = await readFile(join(root, 'resume.json'));
    await writeFile(join(root, 'manifest.json'), JSON.stringify({ format: 'dre-triplet-checkpoint-bundle-1', optimizer_steps: 8050, files }));
    await retireBundle(root);
    expect(await readFile(join(root, 'resume.json'))).toEqual(resume);
    expect(JSON.parse(await readFile(join(root, 'config.json'), 'utf8'))).toEqual({ model: config.model, train: { sampling_seed: 20261015 } });
    const manifest = JSON.parse(await readFile(join(root, 'manifest.json'), 'utf8'));
    expect(manifest.files[0].sha256).toBe(createHash('sha256').update(await readFile(join(root, 'config.json'))).digest('hex'));
    expect(() => retireConfig({ ...config, train: { ...config.train, pointer_loss_weight: 0.5 } })).toThrow('refusing a policy change');
  } finally { await rm(root, { recursive: true }); }
});
