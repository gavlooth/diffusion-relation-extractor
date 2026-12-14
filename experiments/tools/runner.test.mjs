import { afterEach, describe, expect, test } from 'bun:test';
import { mkdtemp, mkdir, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createHash } from 'node:crypto';
import {
  ROOT, buildPlan, execute, skipReason, parseArgs, preflight, prerequisiteTests, requirePrerequisiteSurvival, runArm,
  resolveRegistration, refusalReasons,
} from './runner.mjs';
import { validateEntry } from './validate-entry.mjs';

const ledger = '/ledger/H001-test-claim.json';
const report = path => ({ kind: 'report', path });
const offline = () => ({ tier: 1, kind: 'offline', cost_minutes: 0, control: report('/reports/control.json'), treatment: report('/reports/treatment.json') });
const entry = (tests = [offline()]) => ({ id: 'H001-test-claim', status: 'registered', review: { status: 'approved' }, tests });
const batch = (entries = [{ entry: ledger, test: 0 }]) => ({ entries });
const plan = (value = entry(), options = {}, selection = batch()) => buildPlan(selection, new Map([[ledger, value]]), options);

describe('batch plans and refusal rules', () => {
  test('pairs the two saved reports for decide.mjs and starts nothing else', () => {
    const result = plan();
    expect(result.tests[0].arms.map(arm => arm.source)).toEqual(['/reports/control.json', '/reports/treatment.json']);
    expect(result.tests[0].arms.map(arm => arm.report)).toEqual(['control', 'treatment'].map(arm => `${ROOT}/H001-test-claim/test-0/${arm}/report.json`));
    expect(result.tests[0].decision).toBe(`${ROOT}/H001-test-claim/test-0/decision.json`);
    expect(result.tests[0].decisionCommand.slice(-4)).toEqual([...result.tests[0].arms.map(arm => arm.report), '--test-index', '0']);
  });
  test('a batch needs no pause budget, and an old budget field changes nothing', () => {
    expect(plan(entry(), {}, { ...batch(), budget: { daily_pause_minutes: 0 } })).toEqual(plan());
  });
  test('runs the specific test indices, cheapest tier then cost first', () => {
    const tests = [offline(), { ...offline(), tier: 2, cost_minutes: 20 }, { ...offline(), tier: 2, cost_minutes: 10 }, { ...offline(), tier: 3, cost_minutes: 5 }];
    const selected = batch([3, 1, 0, 2].map(index => ({ entry: ledger, test: index })));
    expect(plan(entry(tests), {}, selected).tests.map(test => test.index)).toEqual([0, 2, 1, 3]);
  });
  test('refuses actions of the retired Rust trainer and evaluator, naming the report workflow', () => {
    const fixed = { kind: 'fixed_checkpoint', bundle: '/checkpoints/frozen', eval: '/bin/eval_modes', args: [], documents: 216 };
    const probe = { kind: 'train_probe', bundle: '/checkpoints/frozen', prod_train: '/bin/prod_train', options: '/options.json', updates: 20, eval: '/bin/eval_modes', documents: 54 };
    for (const action of [fixed, probe]) {
      expect(() => plan(entry([{ ...offline(), tier: 2, treatment: action }]))).toThrow(`${action.kind} actions ran the retired Rust trainer`);
      expect(() => plan(entry([{ ...offline(), tier: 2, treatment: action }]))).toThrow('register its saved report as a report action');
    }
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
  test('admits exactly the entry ids the schema admits and refuses path syntax', () => {
    const admitted = ['H005b-subject-conditioned-object-relation-slot', 'H20261128-r01-a3-end-boundaries', 'H199-empty-weight-per-drawn-document'];
    const refused = ['../escape', 'H05-short', 'H005B-capital-suffix', 'H005bc-two-letters', 'H005b_underscore', 'H005-trailing-', 'H005--double', 'H005-a/b', ''];
    for (const id of [...admitted, ...refused]) {
      const runnerAdmits = !refusalReasons({ ...entry(), id }, 0).includes('invalid entry id');
      const schemaAdmits = !validateEntry({ ...entry(), id }).some(error => error.startsWith('id must'));
      expect([id, runnerAdmits]).toEqual([id, schemaAdmits]);
      expect([id, runnerAdmits]).toEqual([id, admitted.includes(id)]);
    }
  });
  test('refuses empty and duplicate selections and relative paths', () => {
    expect(() => plan(entry(), {}, batch([]))).toThrow('nonempty');
    expect(() => plan(entry(), {}, batch([{ entry: ledger, test: 0 }, { entry: ledger, test: 0 }]))).toThrow('Duplicate');
    expect(() => plan(entry(), {}, batch([{ entry: 'relative.json', test: 0 }]))).toThrow('absolute');
  });
  test('refuses malformed actions', () => {
    const check = (action, message) => expect(() => plan(entry([{ ...offline(), control: action }]))).toThrow(message);
    check({ kind: 'unknown' }, 'Unknown action');
    check(undefined, 'Unknown action');
    check(report('relative.json'), 'absolute');
  });
  test('refuses negative or nonfinite costs and invalid tiers', () => {
    for (const cost_minutes of [-1, Infinity, NaN]) expect(() => plan(entry([{ ...offline(), cost_minutes }]))).toThrow('invalid tier or cost');
    expect(() => plan(entry([{ ...offline(), tier: 0 }]))).toThrow('invalid tier or cost');
  });
  test('plans a dedicated offline command and refuses other dedicated kinds', () => {
    const dedicated = { ...entry([{ tier: 1, kind: 'offline', cost_minutes: 1, command: 'bun /tools/check.mjs ENTRY TEST REPORTS_DIR' }]), pipeline: 'dedicated' };
    const selected = plan(dedicated).tests[0];
    expect(selected.arms).toEqual([]);
    expect(selected.decisionCommand).toEqual([process.execPath, '/tools/check.mjs', ledger, '0', `${selected.directory}/reports`]);
    expect(() => plan({ ...dedicated, tests: [{ ...dedicated.tests[0], kind: 'train_probe' }] })).toThrow('offline only');
  });
});

describe('command line', () => {
  test('accepts the batch and dry run in any order', () => {
    expect(parseArgs(['--batch', '/batch.json', '--dry-run'])).toEqual({ batch: '/batch.json', dryRun: true });
    expect(parseArgs(['--dry-run', '--batch', '/batch.json'])).toEqual({ batch: '/batch.json', dryRun: true });
    expect(parseArgs(['--batch', '/batch.json'])).toEqual({ batch: '/batch.json', dryRun: false });
  });
  test('rejects missing, duplicate and invalid arguments', () => {
    for (const args of [[], ['--batch'], ['--batch', '--dry-run'], ['--batch', 'x', '--other'], ['--batch', 'x', '--batch', 'y'], ['--batch', 'x', '--dry-run', '--dry-run']]) {
      expect(() => parseArgs(args)).toThrow();
    }
  });
  test('names the retired training-pause flags', () => {
    for (const flag of ['--at-step', '--service-owned-by-caller']) expect(() => parseArgs(['--batch', 'x', flag, '5'])).toThrow('retired training pause');
  });
});

describe('saved reports in execution', () => {
  const directories = [];
  afterEach(async () => { for (const directory of directories.splice(0)) await rm(directory, { recursive: true, force: true }); });
  test('copies the exact report bytes beside the decision and refuses a changed registered SHA256', async () => {
    const root = await mkdtemp(join(tmpdir(), 'experiment-report-')); directories.push(root);
    const control = join(root, 'control.json'), treatment = join(root, 'treatment.json');
    await Bun.write(control, '{"arm":"control"}'); await Bun.write(treatment, '{"arm":"treatment"}');
    const digest = createHash('sha256').update('{"arm":"control"}').digest('hex');
    const selected = plan(entry([{ ...offline(), control: { ...report(control), sha256: digest }, treatment: report(treatment) }]), { root });
    selected.tests[0].decisionCommand = [process.execPath, '-e', 'console.log(JSON.stringify({verdict:"SURVIVES"}))'];
    await preflight(selected);
    await execute(selected);
    expect(await Bun.file(selected.tests[0].arms[0].report).text()).toBe('{"arm":"control"}');
    expect(await Bun.file(selected.tests[0].arms[1].report).text()).toBe('{"arm":"treatment"}');
    expect(await Bun.file(join(selected.tests[0].arms[0].directory, 'action.json')).json()).toMatchObject({ completed: true });
    expect(await Bun.file(selected.tests[0].decision).json()).toEqual({ verdict: 'SURVIVES' });
    await Bun.write(control, '{"arm":"changed"}');
    await expect(preflight(selected)).rejects.toThrow('registered SHA256');
  });
  test('a report that changes after preflight is never published and leaves its action incomplete', async () => {
    const root = await mkdtemp(join(tmpdir(), 'experiment-race-')); directories.push(root);
    const source = join(root, 'control.json');
    await Bun.write(source, '{"arm":"reviewed"}');
    const digest = createHash('sha256').update('{"arm":"reviewed"}').digest('hex');
    const selected = plan(entry([{ ...offline(), control: { ...report(source), sha256: digest }, treatment: report(source) }]), { root });
    await preflight(selected);
    await Bun.write(source, '{"arm":"replaced"}');
    const [arm] = selected.tests[0].arms;
    const context = { check() {} };
    await expect(runArm(arm, context)).rejects.toThrow('registered SHA256');
    expect(await Bun.file(arm.report).exists()).toBe(false);
    expect(await Bun.file(join(arm.directory, 'action.json')).json()).toMatchObject({ completed: false });
    expect((await readdir(arm.directory)).sort()).toEqual(['action.json']);
  });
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
  test('accepts registered tier4 report actions', () => {
    const action = report('/reports/existing.json');
    const result = plan(entry([{ tier: 4, kind: 'offline', cost_minutes: 1, control: action, treatment: action }]));
    expect(result.tests[0].tier).toBe(4);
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
    const chosen = buildPlan({ entries: [{ entry: entryPath, test: 1 }] },
      new Map([[entryPath, dry.entry]]), { root: dirname(dirname(selected.directory)), registrations: new Map([[entryPath, { entry_commit: dry.entry_commit, entry_sha256: dry.entry_sha256 }]]) }).tests[0];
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
