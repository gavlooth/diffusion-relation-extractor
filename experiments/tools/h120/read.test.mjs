// tests[1]'s reader (read.mjs probe) on a synthetic probe output: the cost readings of both sides
// (D10), BROKEN on a non-finite sum, and V2 resting on the byte comparisons probe.sh made.
import { expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const READER = resolve(import.meta.dir, 'read.mjs');
const STEP = 9282;
const COMPLETION = 'slot_born_forward_draw_placement_agreeing_slots_keep_their_fact_v2';
const REPORT = 'slot_born_first_settled_terminal_readouts_gold_log_p_fixed_and_rematched_by_training_placement_cost_matched_beside_v2';
const MEMBERS = ['model.bpk', 'optimizer.bpk', 'optimizer_inventory.json', 'resume.json'];

// One update's metrics line; `sums` overrides the denoising sums.
const update = (step, unit, sums = {}) => ({ kind: 'step', step, loss: 10 + step % 10, gradient_norm: 30, seconds: 150 + step % 10,
  memory: { process_peak_rss_bytes: 1e9 }, cuda_memory: { peak_committed_bytes: 5e10 },
  denoising: { denoising_pass: { documents: 93, labelled_facts: 211, own_documents: 39, noise_time: 36.5, pre_birth_slots: 737, openings: 225,
    assigned_facts: 188, empty_targets: 0, repeat_excluded_slots: 708, target_variables: 1535, target_nll: unit + 158.5, unit_remainder_nll: unit,
    forward_hidden_nll: 158.5, count_nll: 0, assignment_coverage: 0.89, ...sums } } });

// A run directory and probe output as probe.sh leaves them. `changed(index, row)` edits the changed
// side's update `index`; `outputs` edits the files probe.sh writes.
function probe({ changed = () => {}, outputs = () => {} } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'h120-probe-'));
  const [run, out, trainer] = ['run', 'out', 'trainer'].map(name => join(root, name));
  for (const dir of [join(run, 'snapshots', String(STEP)), join(out, 'changed'), trainer]) mkdirSync(dir, { recursive: true });
  writeFileSync(join(root, 'options.json'), JSON.stringify({ output: trainer }));
  writeFileSync(join(run, 'run.json'), JSON.stringify({ options: join(root, 'options.json') }));
  const lines = rows => rows.map(row => JSON.stringify(row)).join('\n') + '\n';
  writeFileSync(join(trainer, 'metrics.jsonl'), lines([1, 2, 3].map(n => update(STEP + n, 680))));
  writeFileSync(join(out, 'changed', 'metrics.jsonl'), lines([1, 2, 3].map(n => { const row = update(STEP + n, 1750); changed(n - 1, row); return row; })));
  writeFileSync(join(run, 'driver.jsonl'), lines([{ kind: 'piece_queued', start: STEP, target: STEP + 12 },
    { kind: 'piece_done', start: STEP, target: STEP + 12, code: 0, reached: STEP + 12 }]));
  const manifest = join(run, 'snapshots', String(STEP), 'manifest.json');
  writeFileSync(manifest, JSON.stringify({ format: 'bundle' }));
  const sha = createHash('sha256').update(readFileSync(manifest)).digest('hex');
  const files = {
    'snapshot-step.txt': `${STEP}\n`,
    'provenance.json': { implementation_commit: 'de36b586', prod_train_sha256: 'prod', source_manifest_sha256: sha },
    'conversion.json': { source: run, output: 'converted', report: { source_manifest_sha256: sha, target: { completion_policy: COMPLETION, report_policy: REPORT } } },
    '.converted-bundle-manifest.json': { ablation_switches: { completion_policy: COMPLETION, report_policy: REPORT } },
    '.conversion-byte-checks.json': MEMBERS.map(member => ({ member, source_sha256: member, converted_sha256: member, equal: true })),
    'status.txt': 'probe status\n', 'hold-seconds.txt': '625.0\n', 'trainer-exit.txt': '0\n',
  };
  outputs(files);
  for (const [name, content] of Object.entries(files)) writeFileSync(join(out, name), typeof content === 'string' ? content : JSON.stringify(content));
  const reader = Bun.spawnSync(['bun', READER, 'probe', run, String(STEP), out], { stdout: 'pipe', stderr: 'pipe' });
  try {
    expect(reader.exitCode).toBe(0);
    return JSON.parse(readFileSync(join(out, 'result.json'), 'utf8'));
  } finally { rmSync(root, { recursive: true }); }
}

test('both sides carry loss, gradient norm, seconds and peak memory per update (D10)', () => {
  const result = probe();
  expect(result.verdict).toBe('SHOWN');
  for (const { saved, changed } of result.updates) for (const side of [saved, changed]) {
    expect(Object.keys(side)).toEqual(expect.arrayContaining(['loss', 'gradient_norm', 'seconds', 'memory', 'cuda_memory']));
  }
  expect(result.updates[0].saved).toMatchObject({ loss: 13, gradient_norm: 30, seconds: 153, cuda_memory: { peak_committed_bytes: 5e10 }, unit_remainder_nll: 680 });
});

test('a non-finite sum the verdict reads is BROKEN, on either update of the changed side', () => {
  const first = probe({ changed: (index, row) => { if (index === 0) row.denoising.denoising_pass.count_nll = null; } });
  expect(first.verdict).toBe('BROKEN');
  expect(first.non_finite_values).toEqual([{ side: 'changed', step: STEP + 1, field: 'count_nll' }]);
  const later = probe({ changed: (index, row) => { if (index === 2) row.denoising.denoising_pass.unit_remainder_nll = null; } });
  expect(later.verdict).toBe('BROKEN');
  expect(later.non_finite_values).toEqual([{ side: 'changed', step: STEP + 3, field: 'unit_remainder_nll' }]);
  // A sum the trainer did not write at all is a missing reading, not a non-finite one.
  const absent = probe({ changed: (index, row) => { if (index === 0) delete row.denoising.denoising_pass.forward_hidden_nll; } });
  expect(absent.verdict).toBe('NOT_MEASURED');
});

test('V2 rests on the byte comparisons of the four members, not on a field the converter prints', () => {
  expect(probe().validity.V2.pass).toBe(true);
  const none = probe({ outputs: files => { files['.conversion-byte-checks.json'] = []; } });
  expect([none.validity.V2.pass, none.verdict]).toEqual([false, 'NOT_MEASURED']);
  const differs = probe({ outputs: files => { files['.conversion-byte-checks.json'][1].converted_sha256 = 'other'; } });
  expect(differs.validity.V2.pass).toBe(false);
});
