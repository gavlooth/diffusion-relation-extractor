// derive-bundle.sh on a stand-in bundle in a temporary directory; no real bundle is read.
import { expect, test } from 'bun:test';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';

const sha = text => createHash('sha256').update(text).digest('hex');
const SCRIPT = join(import.meta.dir, 'derive-bundle.sh');

function bundle({ config = { train: { sampling_seed: 20261015, steps: 3 }, other: { sampling: 1 } }, tamper = false } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'h107-derive-')), source = join(dir, 'final-A');
  mkdirSync(source);
  const files = { 'config.json': JSON.stringify(config, null, 2), 'model.bpk': 'weights', 'tokenizer.json': '{}' };
  for (const [name, text] of Object.entries(files)) writeFileSync(join(source, name), text);
  const manifest = { format: 'bundle', ablation_switches: { model: 'm', sampling_seed: String(config.train.sampling_seed) },
    files: Object.entries(files).map(([file, text]) => ({ file, sha256: sha(text) })) };
  writeFileSync(join(source, 'manifest.json'), JSON.stringify(manifest, null, 2));
  if (tamper) writeFileSync(join(source, 'model.bpk'), 'other weights');
  return { dir, source, target: join(dir, 'final-A-seed4') };
}
const derive = (b, seed = '4') => Bun.spawnSync(['bash', SCRIPT, b.source, b.target, seed]);

test('changes only the seed, the config checksum and the seed switch; every other member is the same bytes', () => {
  const b = bundle();
  const r = derive(b);
  expect(r.exitCode).toBe(0);
  const config = JSON.parse(readFileSync(join(b.target, 'config.json'), 'utf8'));
  expect(config.train.sampling_seed).toBe(4);
  expect(config.other.sampling).toBe(1);
  const manifest = JSON.parse(readFileSync(join(b.target, 'manifest.json'), 'utf8'));
  expect(manifest.ablation_switches.sampling_seed).toBe('4');
  expect(manifest.files.find(f => f.file === 'config.json').sha256).toBe(sha(readFileSync(join(b.target, 'config.json'))));
  expect(readFileSync(join(b.target, 'model.bpk'), 'utf8')).toBe('weights');
  const record = JSON.parse(readFileSync(join(b.dir, 'final-A-seed4.derivation.json'), 'utf8'));
  expect(record.sampling_seed).toEqual({ source: 20261015, target: 4 });
  expect(record.target_files['model.bpk']).toBe(record.source_files['model.bpk']);
  expect(record.target_files['config.json']).not.toBe(record.source_files['config.json']);
  expect(derive(b).exitCode).toBe(2);
});

test('refuses a source whose members differ from its manifest, a second seed value or a bad seed', () => {
  const tampered = bundle({ tamper: true });
  expect(derive(tampered).exitCode).toBe(3);
  expect(existsSync(tampered.target)).toBe(false);
  const twice = bundle({ config: { train: { sampling_seed: 20261015 }, eval: { sampling_seed: 7 } } });
  expect(derive(twice).exitCode).toBe(3);
  expect(existsSync(twice.target)).toBe(false);
  expect(derive(bundle(), 'x').exitCode).toBe(2);
});
