import { afterEach, describe, expect, test } from 'bun:test';
import { mkdtemp, mkdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createHash } from 'node:crypto';
import {
  ROOT, GPU_ENV, SERVICE, actionHash, budgetArithmetic, buildPlan, evaluationCommand, execute, skipReason, parseArgs, withProductionService,
  assertPairedResume, assertPairedUpdates, pairedUpdateEvidence, preflight, publishPairedResume, readPairedResume, runArm, assertFreshPair, evaluationEnvironment, trainingEnvironment, prerequisiteTests, requirePrerequisiteSurvival, requireReferencedModel, requireReportModel, resolveRegistration, probeOptions, probeTarget, refusalReasons, reuseReport,
} from './runner.mjs';
import { validateEntry } from './validate-entry.mjs';

const now = Date.parse('2026-11-06T12:00:00Z');
const ledger = '/ledger/H001-test-claim.json';
const report = path => ({ kind: 'report', path });
const fixed = (args = []) => ({ kind: 'fixed_checkpoint', bundle: '/checkpoints/frozen', eval: '/bin/eval_modes', args, documents: 216 });
const probe = () => ({ kind: 'train_probe', bundle: '/checkpoints/frozen', prod_train: '/bin/prod_train', options: '/options.json', option_overrides: { eval_interval: 24 }, updates: 20, eval: '/bin/eval_modes', eval_args: [], documents: 54 });
const offline = () => ({ tier: 1, kind: 'offline', cost_minutes: 0, control: report('/reports/control.json'), treatment: report('/reports/treatment.json') });
const entry = (tests = [offline()]) => ({ id: 'H001-test-claim', status: 'registered', review: { status: 'approved' }, tests });
const batch = (entries = [{ entry: ledger, test: 0 }], cap = 240) => ({ entries, budget: { daily_pause_minutes: cap } });
const plan = (value = entry(), options = {}, selection = batch()) => buildPlan(selection, new Map([[ledger, value]]), { now, ...options });
const pause = (start, end, minutes) => ({ start, end, minutes, entries: [] });

describe('rolling pause budget', () => {
  test('adds planned costs and allows equality with the cap', () => {
    const history = [pause('2026-11-06T10:00:00Z', '2026-11-06T11:00:00Z', 60)];
    const result = budgetArithmetic(history, 180, 240, now);
    expect(result).toMatchObject({ used: 60, requested: 180, total: 240, cap: 240, allowed: true });
    expect(result.arithmetic).toBe('60.000 min used + 180.000 min requested = 240.000 min <= 240.000 min cap (last 24 h)');
  });
  test('refuses GPU overspend with the complete arithmetic', () => {
    const history = [pause('2026-11-06T10:00:00Z', '2026-11-06T11:00:00Z', 60)];
    const value = entry([{ tier: 2, kind: 'fixed_checkpoint', cost_minutes: 181, control: fixed(), treatment: fixed() }]);
    expect(() => plan(value, { history })).toThrow('60.000 min used + 181.000 min requested = 241.000 min > 240.000 min cap (last 24 h)');
  });
  test('report-only batches bypass budget refusal even with declared cost; GPU batches enforce it even at declared cost0', () => {
    const history = [pause('2026-11-06T10:00:00Z', '2026-11-06T11:00:00Z', 260)];
    const offlineResult = plan(entry([{ ...offline(), cost_minutes: 181 }]), { history });
    expect(offlineResult.gpu).toBe(false);
    expect(offlineResult.budget).toMatchObject({ used: 260, requested: 181, total: 441, allowed: false });
    const gpuValue = entry([{ tier: 2, kind: 'fixed_checkpoint', cost_minutes: 0, control: fixed(), treatment: fixed() }]);
    expect(() => plan(gpuValue, { history })).toThrow('260.000 min used + 0.000 min requested = 260.000 min > 240.000 min cap (last 24 h)');
  });
  test('ignores pauses outside the last 24 hours', () => {
    const history = [pause('2026-11-04T11:00:00Z', '2026-11-04T12:00:00Z', 60)];
    expect(budgetArithmetic(history, 240, 240, now).used).toBe(0);
  });
  test('prorates pauses crossing the window boundary', () => {
    const history = [pause('2026-11-05T11:00:00Z', '2026-11-05T13:00:00Z', 120)];
    expect(budgetArithmetic(history, 0, 240, now).used).toBe(60);
  });
  test('does not count future minutes', () => {
    const history = [pause('2026-11-06T11:00:00Z', '2026-11-06T13:00:00Z', 120)];
    expect(budgetArithmetic(history, 0, 240, now).used).toBe(60);
  });
  test('rejects malformed history and invalid costs/caps', () => {
    expect(() => budgetArithmetic([pause('bad', 'bad', 2)], 0, 240, now)).toThrow('Invalid pause');
    expect(() => budgetArithmetic([pause('2026-11-06T11:00:00Z', '2026-11-06T10:00:00Z', 2)], 0, 240, now)).toThrow('Invalid pause');
    for (const invalid of [-1, NaN, Infinity, undefined, '240']) {
      expect(() => budgetArithmetic([], 0, invalid, now)).toThrow();
      expect(() => budgetArithmetic([], invalid, 240, now)).toThrow();
    }
  });
  test('empty history and zero cap allow a free offline test', () => {
    expect(budgetArithmetic([], 0, 0, now).allowed).toBe(true);
  });
});

describe('action identities and reuse', () => {
  test('object key order does not affect identity, including nested overrides', () => {
    const action = probe();
    const reordered = { documents: 54, eval_args: [], eval: action.eval, updates: 20, option_overrides: { eval_interval: 24 }, options: action.options, prod_train: action.prod_train, bundle: action.bundle, kind: action.kind };
    expect(actionHash(action)).toBe(actionHash(reordered));
    expect(actionHash(action)).toMatch(/^[a-f0-9]{64}$/);
  });
  test('argument order, parameter values and checkpoint path affect identity', () => {
    expect(actionHash(fixed(['a', 'b']))).not.toBe(actionHash(fixed(['b', 'a'])));
    expect(actionHash(fixed())).not.toBe(actionHash({ ...fixed(), documents: 54 }));
    expect(actionHash(fixed())).not.toBe(actionHash({ ...fixed(), bundle: '/checkpoints/another' }));
    expect(actionHash(probe())).not.toBe(actionHash({ ...probe(), option_overrides: { eval_interval: 48 } }));
  });
  test('existing reports reuse their supplied path without cache lookup', () => {
    expect(reuseReport(report('/reports/source.json'), new Map())).toBe('/reports/source.json');
  });
  test('GPU actions reuse only the identical action hash', () => {
    const action = fixed(['--coherent-span-mix', '0.5']);
    const cache = new Map([[actionHash(action), '/previous/report.json']]);
    expect(reuseReport(action, cache)).toBe('/previous/report.json');
    expect(reuseReport(fixed(), cache)).toBeNull();
  });
  test('a fully cached GPU test does not pause training', () => {
    const action = fixed();
    const value = entry([{ tier: 2, kind: 'fixed_checkpoint', cost_minutes: 10, control: action, treatment: action }]);
    const result = plan(value, { cache: new Map([[actionHash(action), '/previous/report.json']]) });
    expect(result.gpu).toBe(false);
    expect(result.tests[0].arms.every(arm => arm.commands.length === 0)).toBe(true);
    expect(result.budget.requested).toBe(10);
  });
  test('identical later arms reuse the first planned report', () => {
    const action = fixed();
    const value = entry([{ tier: 2, kind: 'fixed_checkpoint', cost_minutes: 10, control: action, treatment: action }]);
    const result = plan(value);
    expect(result.tests[0].arms[0].gpu).toBe(true);
    expect(result.tests[0].arms[1].gpu).toBe(false);
    expect(result.tests[0].arms[1].reuse).toBe(result.tests[0].arms[0].report);
  });
  test('does not reuse a cache source scheduled for replacement by a different action', () => {
    const action = fixed(), changed = fixed(['--coherent-span-mix', '0.5']);
    const source = `${ROOT}/H001-test-claim/test-0/control/report.json`;
    const value = entry([{ tier: 2, kind: 'fixed_checkpoint', cost_minutes: 10, control: changed, treatment: action }]);
    const result = plan(value, { cache: new Map([[actionHash(action), source]]) });
    expect(result.tests[0].arms[1].reuse).toBeNull();
    expect(result.tests[0].arms[1].gpu).toBe(true);
  });
});

describe('batch plans and refusal rules', () => {
  test('offline actions never require a training pause', () => {
    const result = plan();
    expect(result.gpu).toBe(false);
    expect(result.tests[0].arms.map(arm => arm.reuse)).toEqual(['/reports/control.json', '/reports/treatment.json']);
    expect(result.tests[0].decision).toBe(`${ROOT}/H001-test-claim/test-0/decision.json`);
    expect(result.tests[0].decisionCommand.slice(-2)).toEqual(['--test-index', '0']);
  });
  test('runs the specific test indices, cheapest tier then cost first', () => {
    const tests = [offline(), { ...offline(), tier: 2, cost_minutes: 20 }, { ...offline(), tier: 2, cost_minutes: 10 }, { ...offline(), tier: 3, cost_minutes: 5 }];
    const selected = batch([3, 1, 0, 2].map(index => ({ entry: ledger, test: index })));
    const result = plan(entry(tests), {}, selected);
    expect(result.tests.map(test => test.index)).toEqual([0, 2, 1, 3]);
    expect(result.budget.requested).toBe(35);
  });
  test('plans both evaluation arms and the required CUDA environment', () => {
    const value = entry([{ tier: 2, kind: 'fixed_checkpoint', cost_minutes: 30, control: fixed(), treatment: fixed(['--coherent-span-mix', '0.5']) }]);
    const result = plan(value, { atStep: 2040 });
    expect(result.atStep).toBe(2040);
    expect(result.gpu).toBe(true);
    expect(result.tests[0].arms.map(arm => arm.arm)).toEqual(['control', 'treatment']);
    expect(result.tests[0].arms[1].commands[0]).toEqual(['/bin/eval_modes', '--bundle', '/checkpoints/frozen', '--output', `${ROOT}/H001-test-claim/test-0/treatment/report.json`, '--documents', '216', '--modes', 'proposed', '--bootstrap', '200', '--threads', '1', '--coherent-span-mix', '0.5']);
    expect(GPU_ENV).toMatchObject({ BURN_DEVICE: 'cuda', DRE_CUDA_MEMORY_LIMIT_BYTES: '80000000000', DRE_CUDA_MEMORY_RESERVE_BYTES: '27000000000', CUDA_CACHE_MAXSIZE: '8589934592', CUBECL_ENVIRONMENT: 'triplet-exact-output-20261031-radius24' });
  });
  test('probe plan trains directly and evaluates the private latest checkpoint', () => {
    const value = entry([{ tier: 3, kind: 'train_probe', cost_minutes: 60, control: probe(), treatment: { ...probe(), prod_train: '/bin/prod_train_changed' } }]);
    const result = plan(value);
    for (const arm of result.tests[0].arms) {
      expect(arm.commands[0]).toEqual([arm.action.prod_train, '--config', `${arm.directory}/options.json`]);
      expect(arm.commands[1][2]).toBe(`${arm.directory}/probe-<fresh>/latest`);
    }
  });
  test('rejects probes starting from different checkpoints', () => {
    const value = entry([{ tier: 3, kind: 'train_probe', cost_minutes: 60, control: probe(), treatment: { ...probe(), bundle: '/checkpoints/different' } }]);
    expect(() => plan(value)).toThrow('same checkpoint');
  });
  test('refuses unapproved and terminal entries', () => {
    for (const status of ['pending', 'revise', undefined]) {
      const value = { ...entry(), review: { status } };
      expect(refusalReasons(value, 0)).toContain('review.status must be approved');
      expect(() => plan(value)).toThrow('approved');
    }
    for (const status of ['killed', 'deployed', 'withdrawn']) expect(() => plan({ ...entry(), status })).toThrow();
    for (const status of ['registered', 'approved', 'running', 'survived']) expect(refusalReasons({ ...entry(), status }, 0)).toEqual([]);
  });
  test('refuses missing entries, unsafe ids and invalid test indices', () => {
    expect(() => buildPlan(batch(), new Map())).toThrow('approved');
    expect(() => plan({ ...entry(), id: '../escape' })).toThrow('invalid entry id');
    for (const index of [-1, 1, 0.5, '0']) expect(() => plan(entry(), {}, batch([{ entry: ledger, test: index }]))).toThrow('test index');
  });
  test('refuses empty and duplicate selections, relative paths and invalid at-step', () => {
    expect(() => plan(entry(), {}, batch([]))).toThrow('nonempty');
    expect(() => plan(entry(), {}, batch([{ entry: ledger, test: 0 }, { entry: ledger, test: 0 }]))).toThrow('Duplicate');
    expect(() => plan(entry(), {}, batch([{ entry: 'relative.json', test: 0 }]))).toThrow('absolute');
    expect(() => plan(entry(), { atStep: -1 })).toThrow('--at-step');
  });
  test('refuses malformed action specs and unsupported resume overrides', () => {
    const check = (action, message) => expect(() => plan(entry([{ ...offline(), control: action }]))).toThrow(message);
    check({ kind: 'unknown' }, 'Unknown action');
    check(report('relative.json'), 'absolute');
    check({ ...fixed(), documents: 0 }, 'positive integer');
    check({ ...fixed(), args: [42] }, 'array of strings');
    check({ ...probe(), updates: -1 }, 'positive integer');
    check({ ...probe(), option_overrides: { learning_rate: 0.001 } }, 'does not permit');
    check({ ...probe(), option_overrides: { eval_interval: 0 } }, 'positive integer');
    for (const flag of ['--bundle', '--output=somewhere', '--documents', '--modes=provided', '--bootstrap', '--threads=8']) check(fixed([flag]), 'cannot override');
  });
  test('refuses negative or nonfinite costs and invalid tiers', () => {
    for (const cost_minutes of [-1, Infinity, NaN]) expect(() => plan(entry([{ ...offline(), cost_minutes }]))).toThrow('invalid tier or cost');
    expect(() => plan(entry([{ ...offline(), tier: 0 }]))).toThrow('invalid tier or cost');
  });
});

describe('probe option copying', () => {
  test('preserves unsafe integer tokens, nested objects, escapes, and all unrelated fields', () => {
    const source = '{"seed":18446744073709551492,"output":"/original","eval_interval":6,"nested":{"array":[1,2],"text":"comma, quote\\\" and brace}"},"learning_rate":0.0002}';
    const result = probeOptions(source, { eval_interval: 24, output: '/must-not-use' }, '/fresh/probe');
    expect(result).toContain('"seed":18446744073709551492');
    const parsed = JSON.parse(result);
    expect(parsed.output).toBe('/fresh/probe');
    expect(parsed.eval_interval).toBe(24);
    expect(parsed.nested).toEqual(JSON.parse(source).nested);
    expect(parsed.learning_rate).toBe(0.0002);
  });
  test('supports empty or formatted options and escaped property names', () => {
    expect(JSON.parse(probeOptions('{}', {}, '/probe'))).toEqual({ output: '/probe' });
    expect(JSON.parse(probeOptions(' {\n "out\\u0070ut" : "/old",\n "seed": 9\n} ', {}, '/probe'))).toEqual({ output: '/probe', seed: 9 });
  });
  test('does not mutate caller overrides and rejects forbidden fields', () => {
    const overrides = { eval_interval: 24 };
    probeOptions('{"eval_interval":6}', overrides, '/probe');
    expect(overrides).toEqual({ eval_interval: 24 });
    expect(() => probeOptions('{}', { steps: 20 }, '/probe')).toThrow('does not permit');
    expect(() => probeOptions('[]', {}, '/probe')).toThrow('JSON object');
  });
});

describe('command line', () => {
  test('accepts the requested interface in any option order', () => {
    expect(parseArgs(['--batch', '/batch.json', '--at-step', '2040', '--dry-run'])).toEqual({ batch: '/batch.json', atStep: 2040, dryRun: true, serviceOwnedByCaller: false });
    expect(parseArgs(['--dry-run', '--at-step', '0', '--batch', '/batch.json'])).toEqual({ batch: '/batch.json', atStep: 0, dryRun: true, serviceOwnedByCaller: false });
    expect(parseArgs(['--batch', '/batch.json'])).toEqual({ batch: '/batch.json', atStep: null, dryRun: false, serviceOwnedByCaller: false });
    expect(parseArgs(['--service-owned-by-caller', '--batch', '/batch.json'])).toEqual({ batch: '/batch.json', atStep: null, dryRun: false, serviceOwnedByCaller: true });
  });
  test('rejects missing, duplicate and invalid arguments', () => {
    for (const args of [[], ['--batch'], ['--batch', '--dry-run'], ['--batch', 'x', '--at-step', '-1'], ['--batch', 'x', '--at-step', '1.5'], ['--batch', 'x', '--at-step', '9007199254740992'], ['--batch', 'x', '--other'], ['--batch', 'x', '--batch', 'y'], ['--batch', 'x', '--dry-run', '--dry-run'],
      ['--batch', 'x', '--service-owned-by-caller', '--service-owned-by-caller'], ['--batch', 'x', '--service-owned-by-caller', '--at-step', '5']]) expect(() => parseArgs(args)).toThrow();
  });
  test('caller-owned service: only a read-only check, no stop/start, no recorded pause', async () => {
    const calls = [], pauses = [];
    const run = async args => { calls.push(args); return 3; };
    expect(await withProductionService(run, true, async () => 'done', async (...pause) => { pauses.push(pause); })).toBe('done');
    expect(calls).toEqual([['systemctl', '--user', 'is-active', '--quiet', SERVICE]]);
    expect(pauses).toEqual([]);
  });
  test('caller-owned service aborts before the batch when training is active', async () => {
    let ran = false;
    const run = async () => 0;
    await expect(withProductionService(run, true, async () => { ran = true; }, async () => {})).rejects.toThrow('is active');
    expect(ran).toBe(false);
  });
  test('default service handling stops, restarts even when the batch fails, and records the pause', async () => {
    const calls = [], pauses = [];
    const run = async args => { calls.push(args[2]); return 0; };
    await expect(withProductionService(run, false, async () => { calls.push('batch'); throw Error('batch failed'); },
      async (start, end) => { pauses.push(end >= start); })).rejects.toThrow('batch failed');
    expect(calls).toEqual(['stop', 'batch', 'start', 'is-active']);
    expect(pauses).toEqual([true]);
  });
  test('evaluation command selects proposed mode and does not shell-expand arguments', () => {
    const action = fixed(['--custom', 'space ; literal']);
    expect(evaluationCommand(action, '/report.json').slice(-2)).toEqual(['--custom', 'space ; literal']);
  });
});

describe('paired saved-state admission before evaluation', () => {
  const resume = () => ({
    next_step: 1849, total_steps: 10000, rng_seed: 20261015, consumed_tokens: 14900000, accumulation: 1, batch_documents: 128, batch_tokens: 8192,
    packing: { row_tokens: 512 }, packing_policy: 'same-packing',
    learning_rate_decay: { start_step: 1823, updates: 1000, initial_rate: 0.0001882343061807506, final_rate: 0.00001882343061807506 },
    loader: { config: { seed: 20261015, tokenizer_config: '/control/latest/tokenizer.json', allocation_recovery: '/control/allocation-recovery.json' },
      next_sequence: 126188, rng_state: 'preserved', pending: [{ id: 'next-document' }], positions: [{ byte_offset: 123 }] },
    recorded_options: { output: '/control', seed: 20261015, eval_interval: 48, draws_per_round: 16, precision: 'fp32' },
  });
  test('accepts equal cursors and schedules while ignoring only output-derived paths', () => {
    const control = resume(), treatment = resume();
    treatment.recorded_options.output = '/probe';
    treatment.loader.config.tokenizer_config = '/probe/latest/tokenizer.json';
    treatment.loader.config.allocation_recovery = '/probe/allocation-recovery.json';
    expect(assertPairedResume(JSON.stringify(control), JSON.stringify(treatment))).toMatchObject({ next_step: 1849, seed: 20261015, data_cursor_equal: true });
  });
  test('rejects overshoot, seed, data cursor, learning-rate and other setting differences', () => {
    for (const mutate of [
      value => value.next_step++,
      value => value.rng_seed++,
      value => value.loader.next_sequence++,
      value => value.loader.pending[0].id = 'different-document',
      value => value.loader.positions[0].byte_offset++,
      value => value.learning_rate_decay.initial_rate *= 0.5,
      value => value.recorded_options.precision = 'bf16_mixed',
    ]) {
      const treatment = resume(); mutate(treatment);
      expect(() => assertPairedResume(JSON.stringify(resume()), JSON.stringify(treatment))).toThrow('Paired resume differs');
    }
  });
  test('compares adjacent full-width RNG integers without double rounding', () => {
    const text = JSON.stringify(resume()).replace('"rng_state":"preserved"', '"rng_state":18446744073709551556');
    expect(assertPairedResume(text, text).data_cursor_equal).toBe(true);
    expect(() => assertPairedResume(text, text.replace('18446744073709551556', '18446744073709551557'))).toThrow('loader cursor');
  });
  test('refuses relative paired-resume paths in plans', () => {
    const action = { ...probe(), paired_resume: 'resume.json' };
    expect(() => plan(entry([{ tier: 3, kind: 'train_probe', cost_minutes: 1, control: report('/control'), treatment: action }]))).toThrow('paired_resume');
  });
  test('native schedules require equal total steps and actual optimizer settings, not a synthetic decay', () => {
    const native=resume();delete native.learning_rate_decay;
    const text=JSON.stringify(native);
    const config={train:{optimizer:{learning_rate:0.0002,warmup_steps:212,final_learning_rate_fraction:0.1}}};
    expect(assertPairedResume(text,text,{control:config,treatment:config}).learning_rate_equal).toBe(true);
    expect(()=>assertPairedResume(text,text)).toThrow('native optimizer');
    expect(()=>assertPairedResume(text,text,{control:config,treatment:{train:{optimizer:{learning_rate:0.001}}}})).toThrow('native optimizer');
    expect(()=>assertPairedResume(text,text,{control:{train:{optimizer:{}}},treatment:{train:{optimizer:{}}}})).toThrow('incomplete');
    const changed=structuredClone(native);changed.total_steps=1000;
    expect(()=>assertPairedResume(text,JSON.stringify(changed),{control:config,treatment:config})).toThrow('total_steps');
    delete changed.total_steps;
    expect(()=>assertPairedResume(JSON.stringify(changed),JSON.stringify(changed),{control:config,treatment:config})).toThrow('total_steps');
    changed.total_steps=native.total_steps;changed.learning_rate_decay=null;
    expect(()=>assertPairedResume(text,JSON.stringify(changed),{control:config,treatment:config})).toThrow('learning_rate_decay');
  });
});

test('paired probe targets come from the saved endpoint, not a hard-coded update count', () => {
  expect(probeTarget({ next_step: 1823 }, { paired_resume: '/control/resume.json' }, { next_step: 1849 })).toBe(1849);
  expect(probeTarget({ next_step: 1824 }, { paired_resume: '/control/resume.json' }, { next_step: 1849 })).toBe(1849);
  expect(() => probeTarget({ next_step: 1823 }, { updates: 25 }, { next_step: 1849 })).toThrow('Registered updates');
  expect(() => probeTarget({ next_step: 1849 }, {}, { next_step: 1849 })).toThrow('Invalid probe');
  expect(probeTarget({ next_step: 10 }, { updates: 2 })).toBe(12);
});

test('paired resume journals preserve a full-width seed without JSON serialization failure', () => {
  const value = { next_step: 1849, total_steps: 10000, rng_seed: 1, consumed_tokens: 1, accumulation: 1, batch_documents: 1, batch_tokens: 1,
    packing: {}, packing_policy: 'same', learning_rate_decay: null, loader: { config: {}, next_sequence: 1 }, recorded_options: { output: '/run' } };
  const text = JSON.stringify(value).replace('"rng_seed":1', '"rng_seed":18446744073709551557');
  const checked = assertPairedResume(text, text);
  expect(checked.seed).toBe('18446744073709551557');
  expect(() => JSON.stringify(checked)).not.toThrow();
});

describe('registered tier4 and persistent prerequisite survival', () => {
  const directories = [];
  afterEach(async () => { for (const directory of directories.splice(0)) await rm(directory, { recursive: true, force: true }); });
  async function previousResult() {
    const root = await mkdtemp(join(tmpdir(), 'experiment-prerequisite-')); directories.push(root);
    const directory = join(root, 'H001-test-claim', 'test-1');
    const previous = join(root, 'H001-test-claim', 'test-0'); await mkdir(previous, { recursive: true });
    const reports = {}, inventory = {};
    for (const arm of ['control', 'treatment']) {
      reports[arm] = join(previous, `${arm}.json`);
      const report = { evaluator_sha256: `evaluator-${arm}`, model_sha256: `weights-${arm}`, cohort: { sha256: 'same-cohort' } };
      const text = JSON.stringify(report); await Bun.write(reports[arm], text);
      inventory[arm] = { sha256: createHash('sha256').update(text).digest('hex'), evaluator_sha256: report.evaluator_sha256,
        model_sha256: report.model_sha256, cohort_sha256: report.cohort.sha256 };
    }
    const selected = { id: 'H001-test-claim', entry: ledger, index: 1, directory, prerequisites: [0], entry_commit: 'registered-commit', entry_sha256: 'registered-entry-hash' };
    const decision = { id: selected.id, test_index: 0, verdict: 'SURVIVES', entry_commit: selected.entry_commit,
      entry_sha256: selected.entry_sha256, cohort_sha256: 'same-cohort', reports, report_inventory: inventory };
    const path = join(previous, 'decision.json'); await Bun.write(path, JSON.stringify(decision));
    return { selected, decision, path };
  }
  test('accepts registered tier4 fixed-checkpoint and offline actions', () => {
    for (const kind of ['fixed_checkpoint', 'offline']) {
      const action = kind === 'offline' ? report('/reports/existing.json') : fixed();
      const result = plan(entry([{ tier: 4, kind, cost_minutes: 1, control: action, treatment: action }]));
      expect(result.tests[0].tier).toBe(4);
    }
  });
  test('keeps explicitly required equal-tier tests before cheaper dependants', () => {
    const tests = [{ ...offline(), tier: 3, cost_minutes: 10 }, { ...offline(), tier: 3, requires_survival: [0] }];
    const result = plan(entry(tests), {}, batch([{ entry: ledger, test: 1 }, { entry: ledger, test: 0 }]));
    expect(result.tests.map(test => test.index)).toEqual([0, 1]);
    expect(prerequisiteTests(entry([...tests, { ...offline(), tier: 4 }]), 2)).toEqual([0, 1]);
  });
  test('accepts a prior survival only for this exact committed entry and unchanged reports', async () => {
    const { selected } = await previousResult();
    await expect(requirePrerequisiteSurvival(selected)).resolves.toBeUndefined();
  });
  test('verifies a dedicated prerequisite by its successful command output', async () => {
    const { selected, decision, path } = await previousResult();
    delete decision.reports;
    delete decision.report_inventory;
    await Bun.write(path, JSON.stringify(decision));
    const previous = dirname(path);
    const output = join(previous, 'decide.stdout.log');
    await Bun.write(output, JSON.stringify(decision));
    await Bun.write(join(previous, 'decide.timing.json'), JSON.stringify({ code: 0, killed: false }));
    const dedicated = { ...selected, dedicated: true };
    await expect(requirePrerequisiteSurvival(dedicated)).resolves.toBeUndefined();
    await Bun.write(output, '{}');
    await expect(requirePrerequisiteSurvival(dedicated)).rejects.toThrow('dedicated command result changed');
  });
  test('rejects a kill, wrong entry, wrong test, stale commit or revised criteria across batches', async () => {
    for (const mutate of [value => value.verdict = 'KILLED', value => value.id = 'H999-other',
      value => value.test_index = 3, value => value.entry_commit = 'old-commit', value => value.entry_sha256 = 'old-criteria']) {
      const { selected, decision, path } = await previousResult(); mutate(decision); await Bun.write(path, JSON.stringify(decision));
      await expect(requirePrerequisiteSurvival(selected)).rejects.toThrow('did not survive under this committed entry');
    }
  });
  test('rejects missing decisions, uncommitted provenance and changed or unidentified reports', async () => {
    const { selected, decision, path } = await previousResult();
    await expect(requirePrerequisiteSurvival({ ...selected, entry_commit: null })).rejects.toThrow('committed entry');
    await rm(path); await expect(requirePrerequisiteSurvival(selected)).rejects.toThrow();
    await Bun.write(path, JSON.stringify(decision));
    await Bun.write(decision.reports.treatment, '{}');
    await expect(requirePrerequisiteSurvival(selected)).rejects.toThrow('report identity changed');
    const second = await previousResult(); delete second.decision.report_inventory;
    await Bun.write(second.path, JSON.stringify(second.decision));
    await expect(requirePrerequisiteSurvival(second.selected)).rejects.toThrow('identity changed or is missing');
  });
  test('pending selected prerequisites are deferred in preflight, not bypassed at execution', async () => {
    const { selected, path } = await previousResult(); await rm(path);
    await expect(requirePrerequisiteSurvival(selected, new Set([`${ledger}/0`]))).resolves.toBeUndefined();
    await expect(requirePrerequisiteSurvival(selected)).rejects.toThrow();
  });
  test('registers evaluation16GB separately without changing training80GB', () => {
    expect(evaluationEnvironment({ ...probe(), eval_memory_limit_bytes: 16000000000 }).DRE_CUDA_MEMORY_LIMIT_BYTES).toBe('16000000000');
    expect(GPU_ENV.DRE_CUDA_MEMORY_LIMIT_BYTES).toBe('80000000000');
    for (const value of [0, -1, Infinity, '16000000000']) expect(() => plan(entry([{ ...offline(), treatment: { ...fixed(), eval_memory_limit_bytes: value } }]))).toThrow('eval_memory_limit_bytes');
  });
  test('registers only a training allocation cap without relaxing evaluation or other settings', () => {
    const action = { ...probe(), train_memory_limit_bytes: 90000000000, eval_memory_limit_bytes: 16000000000 };
    expect(trainingEnvironment(probe())).toBe(GPU_ENV);
    expect(trainingEnvironment(action)).toEqual({ ...GPU_ENV, DRE_CUDA_MEMORY_LIMIT_BYTES: '90000000000' });
    expect(evaluationEnvironment(action)).toEqual({ ...GPU_ENV, DRE_CUDA_MEMORY_LIMIT_BYTES: '16000000000' });
    expect(GPU_ENV.DRE_CUDA_MEMORY_LIMIT_BYTES).toBe('80000000000');
    expect(actionHash(action)).not.toBe(actionHash({ ...action, train_memory_limit_bytes: 80000000000 }));
    const spec = value => entry([{ tier: 3, kind: 'train_probe', cost_minutes: 1, control: report('/control'), treatment: value }]);
    const schema = value => validateEntry({ ...spec(value), created: '2026-11-08T00:00:00Z',
      claim: 'Fixture cap comparison.', mechanism: 'Fixture allocation cap.', confounders: [],
      signature: [{ metric: 'f1', direction: 'up', min_effect: 0 }], guardrails: [], decision: null,
      review: { status: 'approved', notes: '' } });
    expect(schema(action)).toEqual([]);
    expect(() => plan(spec(action))).not.toThrow();
    for (const value of [0, -1, Infinity, 90000000001, '90000000000']) {
      expect(() => plan(spec({ ...action, train_memory_limit_bytes: value }))).toThrow('train_memory_limit_bytes');
      expect(schema({ ...action, train_memory_limit_bytes: value }).join(' ')).toContain('train_memory_limit_bytes');
    }
    for (const other of [fixed(), report('/report')]) {
      expect(() => plan(spec({ ...other, train_memory_limit_bytes: 90000000000 }))).toThrow('train_memory_limit_bytes');
      expect(schema({ ...other, train_memory_limit_bytes: 90000000000 }).join(' ')).toContain('train_memory_limit_bytes');
    }
    expect(() => plan(spec({ ...action, option_overrides: { learning_rate: 0.01 } }))).toThrow('learning_rate');
  });
  test('requires the exact surviving model before evaluation and in the resulting report', async () => {
    const { selected, decision, path } = await previousResult();
    const bundle = join(selected.directory, 'saved-1849'); await mkdir(bundle, { recursive: true });
    const bytes = 'the exact surviving treatment weights';
    const expected = createHash('sha256').update(bytes).digest('hex');
    const prior = await Bun.file(decision.reports.treatment).json(); prior.model_sha256 = expected;
    const text = JSON.stringify(prior); await Bun.write(decision.reports.treatment, text);
    Object.assign(decision.report_inventory.treatment, { model_sha256: expected, sha256: createHash('sha256').update(text).digest('hex') });
    await Bun.write(path, JSON.stringify(decision));
    await Bun.write(join(bundle, 'manifest.json'), JSON.stringify({ files: [{ file: 'model.bpk', sha256: expected }] }));
    await Bun.write(join(bundle, 'model.bpk'), bytes);
    const arm = { action: { ...fixed(), bundle, model_from_test: { test: 0, arm: 'treatment' } } };
    await expect(requireReferencedModel(selected, arm)).resolves.toBe(expected);
    expect(() => requireReportModel({ model_sha256: expected }, expected)).not.toThrow();
    expect(() => requireReportModel({ model_sha256: 'another-valid-v8-model' }, expected)).toThrow('report differs');
    await Bun.write(join(bundle, 'model.bpk'), 'a different valid v8 checkpoint');
    await expect(requireReferencedModel(selected, arm)).rejects.toThrow('bundle differs');
    await expect(requireReferencedModel({ ...selected, prerequisites: [] }, arm)).rejects.toThrow('registered prerequisite');
  });
  test('a committed later-batch dry run resolves provenance and admits valid persisted survival', async () => {
    const { selected, decision, path } = await previousResult();
    const repository = join(selected.directory, 'repo'); await mkdir(repository, { recursive: true });
    const entryPath = join(repository, 'H001-test-claim.json');
    const spec = { ...entry([offline(), { ...offline(), tier: 4, requires_survival: [0] }]),
      created: '2026-11-08T00:00:00Z', claim: 'Fixture utility comparison.', mechanism: 'Fixture mechanism.',
      signature: [{ metric: 'f1', direction: 'up', min_effect: 0 }], guardrails: [], confounders: [],
      review: { status: 'approved', notes: 'Fixture only.' }, decision: null };
    await Bun.write(entryPath, JSON.stringify(spec));
    const git = args => {
      const result = Bun.spawnSync(['git', '-C', repository, ...args], { stdout: 'pipe', stderr: 'pipe' });
      if (result.exitCode) throw Error(result.stderr.toString()); return result.stdout.toString().trim();
    };
    git(['init']); git(['add', '.']);
    git(['-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', '-c', 'commit.gpgsign=false', 'commit', '-m', 'Register fixture']);
    const dry = await resolveRegistration(entryPath, { dryRun: true });
    const actual = await resolveRegistration(entryPath);
    expect(dry.entry_commit).toBe(git(['rev-parse', 'HEAD']));
    expect(dry.entry_sha256).toBe(actual.entry_sha256);
    Object.assign(decision, { entry_commit: dry.entry_commit, entry_sha256: dry.entry_sha256 });
    await Bun.write(path, JSON.stringify(decision));
    const chosen = buildPlan({ entries: [{ entry: entryPath, test: 1 }], budget: { daily_pause_minutes: 240 } },
      new Map([[entryPath, dry.entry]]), { root: dirname(dirname(selected.directory)), registrations: new Map([[entryPath, { entry_commit: dry.entry_commit, entry_sha256: dry.entry_sha256 }]]), now }).tests[0];
    await expect(requirePrerequisiteSurvival(chosen)).resolves.toBeUndefined();
    await Bun.write(entryPath, JSON.stringify({ ...spec, mechanism: 'Uncommitted draft revision.' }));
    const draft = await resolveRegistration(entryPath, { dryRun: true });
    expect(draft.draft).toBe(true); expect(draft.entry_commit).toBeUndefined();
    await expect(requirePrerequisiteSurvival({ ...chosen, entry_commit: draft.entry_commit, entry_sha256: draft.entry_sha256 })).rejects.toThrow('committed entry');
    await expect(requirePrerequisiteSurvival({ ...chosen, draft: true, entry_commit: draft.entry_commit }, new Set([`${entryPath}/0`]))).rejects.toThrow('Draft dry runs cannot admit');
  });
});

describe('registered tests that run after earlier kills', () => {
  const directories = [];
  afterEach(async () => { for (const directory of directories.splice(0)) await rm(directory, { recursive: true, force: true }); });
  const schema = tests => validateEntry({ ...entry(tests), created: '2026-11-09T00:00:00Z',
    claim: 'Compare every registered window.', mechanism: 'Fixed window summaries.', confounders: [],
    signature: [{ metric: 'f1', direction: 'up', min_effect: 0 }], guardrails: [], decision: null,
    review: { status: 'approved', notes: '' } });
  test('validates unique earlier indices and refuses survival conflicts', () => {
    expect(schema([offline(), { ...offline(), runs_regardless_of: [0] }])).toEqual([]);
    for (const value of [null, '0', [0, 0], [-1], [1], [0.5], ['0']]) {
      expect(schema([offline(), { ...offline(), runs_regardless_of: value }]).join(' ')).toContain('runs_regardless_of');
    }
    for (const test of [{ ...offline(), tier: 2 }, { ...offline(), requires_survival: [0] }]) {
      expect(schema([offline(), { ...test, runs_regardless_of: [0] }]).join(' ')).toContain('survival prerequisites');
    }
  });
  test('requires an exemption for every killed test of this entry only', () => {
    const chosen = { id: 'H001-test-claim', runs_regardless_of: [1, 2] };
    const stopped = new Map([['H999-other', new Map([[0, 'KILLED']])]]);
    expect(skipReason(chosen, stopped)).toBeNull();
    stopped.set(chosen.id, new Map([[1, 'KILLED'], [2, 'INCONCLUSIVE']]));
    expect(skipReason(chosen, stopped)).toBeNull();
    expect(skipReason({ ...chosen, runs_regardless_of: [1] }, stopped)).toBe('Earlier test 2 returned INCONCLUSIVE');
    stopped.get(chosen.id).set(0, 'KILLED');
    expect(skipReason(chosen, stopped)).toBe('Earlier test 0 returned KILLED');
  });
  test('orders selected exempted comparisons after their registered earlier tests without adding survival prerequisites', () => {
    const tests = [offline(), { ...offline(), runs_regardless_of: [0] }, { ...offline(), runs_regardless_of: [0, 1] }];
    const result = plan(entry(tests), {}, batch([2, 1, 0].map(test => ({ entry: ledger, test }))));
    expect(result.tests.map(test => test.index)).toEqual([0, 1, 2]);
    expect(result.tests.every(test => test.prerequisites.length === 0)).toBe(true);
  });
  test.each(['KILLED', 'INCONCLUSIVE'])('honors mandatory comparisons after %s while preserving default skips', async verdict => {
    const root = await mkdtemp(join(tmpdir(), 'experiment-kill-')); directories.push(root);
    const source = join(root, 'source.json'); await Bun.write(source, '{}');
    const tests = [
      offline(),
      { ...offline(), runs_regardless_of: [0] },
      offline(),
      { ...offline(), runs_regardless_of: [0, 1] },
      { ...offline(), runs_regardless_of: [0] },
    ].map(test => ({ ...test, control: report(source), treatment: report(source) }));
    const selected = plan(entry(tests), { root }, batch(tests.map((_, test) => ({ entry: ledger, test }))));
    expect(selected.tests.map(test => test.runs_regardless_of)).toEqual([[], [0], [], [0, 1], [0]]);
    for (const test of selected.tests) test.decisionCommand = [process.execPath, '-e',
      `console.log(JSON.stringify({verdict:${JSON.stringify(test.index < 2 ? verdict : 'SURVIVES')}}))`];
    await execute(selected);
    for (const index of [0, 1, 3]) expect(await Bun.file(selected.tests[index].decision).exists()).toBe(true);
    for (const index of [2, 4]) {
      expect(await Bun.file(selected.tests[index].decision).exists()).toBe(false);
      expect(await Bun.file(join(selected.tests[index].directory, 'skip.json')).json()).toMatchObject({
        test: index, reason: expect.stringContaining(verdict),
      });
    }
  });
});

describe('fresh paired endpoint publication',()=>{
  const directories=[];
  afterEach(async()=>{for(const directory of directories.splice(0))await rm(directory,{recursive:true,force:true});});
  async function fixture(){
    const root=await mkdtemp(join(tmpdir(),'fresh-pair-'));directories.push(root);
    const bundle=join(root,'source');await mkdir(bundle);
    const state={next_step:1823,recorded_options:{seed:20261015}};
    await Bun.write(join(bundle,'resume.json'),JSON.stringify(state));
    const executable=join(root,'binary'),options=join(root,'options.json');
    await Bun.write(executable,'fixture');await Bun.write(options,JSON.stringify(state.recorded_options));
    const control={...probe(),bundle,prod_train:executable,eval:executable,options,updates:26};
    const endpoint=join(root,'paired-control-1849','resume.json');
    const treatment={...control,paired_resume:endpoint};
    const selected=plan(entry([{tier:3,kind:'train_probe',cost_minutes:1,control,treatment}]),{root,
      cache:new Map([[actionHash(control),'/stale/control.json'],[actionHash(treatment),'/stale/treatment.json']])});
    return {root,bundle,control,treatment,endpoint,selected};
  }
  test('preflight defers the nonexistent endpoint and refuses cached arms',async()=>{
    const f=await fixture();
    expect(f.selected.tests[0].fresh_pair).toBe(f.endpoint);
    expect(f.selected.tests[0].arms.every(arm=>arm.reuse===null)).toBe(true);
    await expect(preflight(f.selected)).resolves.toBeUndefined();
    const provenance=`${dirname(f.endpoint)}.provenance.json`;await Bun.write(provenance,'{}');
    await expect(preflight(f.selected)).rejects.toThrow('already exists');await rm(provenance);
    await mkdir(dirname(f.endpoint));await Bun.write(f.endpoint,'{}');
    await expect(preflight(f.selected)).rejects.toThrow('already exists');
  });
  test('rejects unequal update counts or guarded continuation before training',async()=>{
    const f=await fixture();
    for(const treatment of [{...f.treatment,updates:25},{...f.treatment,guard_resumes:{max_restarts:1}}]){
      expect(()=>plan(entry([{tier:3,kind:'train_probe',cost_minutes:1,control:f.control,treatment}]))).toThrow('Fresh paired');
    }
  });
  test('executes both fresh arms and publishes the control endpoint only after training',async()=>{
    const f=await fixture();const selected=f.selected.tests[0];let training=0;
    const initial={next_step:1823,total_steps:10000,rng_seed:20261015,consumed_tokens:100,
      accumulation:1,batch_documents:128,batch_tokens:8192,packing:{row_tokens:512},packing_policy:'native',
      loader:{config:{seed:20261015},next_sequence:1,allocation_recovery:{batches:{old:{step:698}},skipped_documents:{}}},
      recorded_options:{seed:20261015}};
    const save=async(latest,state)=>{
      await Bun.write(join(latest,'resume.json'),JSON.stringify(state));
      await Bun.write(join(latest,'config.json'),JSON.stringify({train:{optimizer:{learning_rate:0.0002,warmup_steps:212,final_learning_rate_fraction:0.1}}}));
      for(const file of ['model.bpk','optimizer.bpk'])await Bun.write(join(latest,file),'fixture');
      const files=[];
      for(const file of ['resume.json','config.json','model.bpk','optimizer.bpk'])
        files.push({file,sha256:createHash('sha256').update(await Bun.file(join(latest,file)).text()).digest('hex')});
      await Bun.write(join(latest,'manifest.json'),JSON.stringify({optimizer_steps:state.next_step,files}));
    };
    await save(f.bundle,initial);
    const outputs=[];
    const context={reports:new Map(),check(){},async command(args){
      if(args.includes('--config')){
        const options=await Bun.file(args[args.indexOf('--config')+1]).json();
        if(training===0)expect(await Bun.file(f.endpoint).exists()).toBe(false);
        else expect((await Bun.file(f.endpoint).json()).next_step).toBe(1849);
        training++;outputs.push(options.output);
        const state={...structuredClone(initial),next_step:1849,consumed_tokens:200,recorded_options:options};
        state.loader.next_sequence=27;await save(join(options.output,'latest'),state);
        const phase_file=join(options.output,'phases.jsonl');
        const rows=Array.from({length:26},(_,i)=>({kind:'step',step:1824+i,learning_rate:0.0002,
          logical_documents:128,tokens:8192,slots:2048,physical_microbatches:1}));
        await Bun.write(join(options.output,'metrics.jsonl'),[{kind:'start',phase_file},...rows,{kind:'finish',memory_guard:false}]
          .map(row=>JSON.stringify(row)).join('\n')+'\n');
        await Bun.write(phase_file,rows.map((row,i)=>JSON.stringify({kind:'microbatch_objective_complete',step:1823+i,
          microbatch:0,tokens:8192,slots:2048,logical_documents:128,shape:{batch:1,tokens:8192,queries:2048},placement:[[0,1]]})).join('\n')+'\n');
      }else await Bun.write(args[args.indexOf('--output')+1],JSON.stringify({model_sha256:createHash('sha256').update('fixture').digest('hex')}));
      return {code:0,signal:null,killed:false};
    }};
    await preflight(f.selected);
    await runArm(selected.arms[0],context,selected);
    await runArm(selected.arms[1],context,selected);
    expect(training).toBe(2);expect(outputs[0]).not.toBe(outputs[1]);
    await expect(assertFreshPair(selected)).resolves.toBeUndefined();
    expect((await Bun.file(join(selected.saved_treatment,'manifest.json')).json()).optimizer_steps).toBe(1849);
    const provenance=await Bun.file(selected.treatment_publication.provenance).json();
    expect(provenance).toMatchObject({entry:selected.id,arm:'treatment',action_sha256:selected.arms[1].hash});
    await Bun.write(join(outputs[0],'allocation-recovery.json'),JSON.stringify({batches:{new:{step:1823}},skipped_documents:{}}));
    await expect(assertFreshPair(selected)).rejects.toThrow('recovery/exclusions');
    expect(await Bun.file(join(selected.arms[1].directory,'paired-updates.json')).json())
      .toMatchObject({updates:26,physical_plans_equal:true});
    expect((await Bun.file(join(selected.arms[0].directory,'action.json')).json()).completed).toBe(true);
    expect((await Bun.file(join(selected.arms[1].directory,'action.json')).json()).completed).toBe(true);
  });
  test('requires complete identical physical plans, including document placement',async()=>{
    const f=await fixture();const dirs=[join(f.root,'control'),join(f.root,'treatment')];
    const physical={kind:'microbatch_objective_complete',step:1823,microbatch:0,tokens:8192,slots:2048,
      logical_documents:128,shape:{batch:2,tokens:4096,queries:1024},placement:[[0,1],[2,3]]};
    const jsonl=rows=>rows.map(row=>JSON.stringify(row)).join('\n')+'\n';
    for(const dir of dirs){
      await mkdir(dir);const phase_file=join(dir,'phases.jsonl');
      await Bun.write(phase_file,jsonl([physical]));
      await Bun.write(join(dir,'metrics.jsonl'),jsonl([{kind:'start',phase_file},
        {kind:'step',step:1824,learning_rate:0.0002,logical_documents:128,tokens:8192,slots:2048,physical_microbatches:1}]));
    }
    await expect(pairedUpdateEvidence(...dirs,1823,1)).resolves.toMatchObject({physical_plans_equal:true});
    const file=join(dirs[1],'phases.jsonl');
    await Bun.write(file,jsonl([{...physical,placement:[[0,2],[1,3]]}]));
    await expect(pairedUpdateEvidence(...dirs,1823,1)).rejects.toThrow('physical plans differ');
    await Bun.write(file,jsonl([{...physical,placement:undefined}]));
    await expect(pairedUpdateEvidence(...dirs,1823,1)).rejects.toThrow('document placement');
    await Bun.write(file,jsonl([{kind:'other'}]));
    await expect(pairedUpdateEvidence(...dirs,1823,1)).rejects.toThrow('complete physical-plan');
  });
  test('publishes only a verified completed bundle, refuses overwrite and detects mutation',async()=>{
    const f=await fixture();
    await expect(readPairedResume(undefined)).rejects.toThrow('not published');
    await expect(publishPairedResume(f.endpoint,f.bundle)).rejects.toThrow();
    const files=[];
    for(const [file,bytes]of Object.entries({'model.bpk':'weights','optimizer.bpk':'Adam','config.json':'{}',
      'resume.json':JSON.stringify({next_step:1849})})){
      await Bun.write(join(f.bundle,file),bytes);files.push({file,sha256:createHash('sha256').update(bytes).digest('hex')});
    }
    await Bun.write(join(f.bundle,'manifest.json'),JSON.stringify({optimizer_steps:1849,files}));
    const publication=await publishPairedResume(f.endpoint,f.bundle);
    expect((await readPairedResume(publication)).next_step).toBe(1849);
    await expect(publishPairedResume(f.endpoint,f.bundle)).rejects.toThrow();
    await Bun.write(join(publication.latest,'model.bpk'),'changed weights');
    await expect(readPairedResume(publication)).rejects.toThrow('checksum differs');
    await Bun.write(join(publication.latest,'model.bpk'),'weights');
    const original=await Bun.file(publication.provenance).text();await Bun.write(publication.provenance,'{}');
    await expect(readPairedResume(publication)).rejects.toThrow('provenance changed');
    await Bun.write(publication.provenance,original);
    await Bun.write(f.endpoint,JSON.stringify({next_step:1850}));
    await expect(readPairedResume(publication)).rejects.toThrow('changed');
  });
});

test('fresh paired updates compare realized native rates and physical counts before evaluation',()=>{
  const rows=[0,1].map(i=>({kind:'step',step:1824+i,learning_rate:0.0002-i*1e-8,logical_documents:128,tokens:8192,slots:2048,physical_microbatches:2}));
  expect(assertPairedUpdates(rows,structuredClone(rows),1823,2).realized_learning_rates).toEqual(rows.map(row=>row.learning_rate));
  for(const field of ['learning_rate','logical_documents','tokens','slots','physical_microbatches']){
    const changed=structuredClone(rows);changed[0][field]*=2;
    expect(()=>assertPairedUpdates(rows,changed,1823,2)).toThrow(field);
  }
  expect(()=>assertPairedUpdates(rows,rows.slice(1),1823,2)).toThrow('missing or extra');
  const invalid=structuredClone(rows);invalid[0].learning_rate=NaN;
  expect(()=>assertPairedUpdates(invalid,invalid,1823,2)).toThrow('invalid step/rate');
});
