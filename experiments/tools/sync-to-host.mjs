// Mirror the committed repository state to the training host so the runner can verify pre-registration.
// Usage (repository root): bun experiments/tools/sync-to-host.mjs [--host dgx-christos] [--path /home/christos/dre-scratch/experiments/repo]
const args = process.argv.slice(2);
const option = (name, fallback) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : fallback; };
const host = option('--host', 'dgx-christos');
const path = option('--path', '/home/christos/dre-scratch/experiments/repo');
const run = (cmd, input) => {
  const r = Bun.spawnSync(cmd, { stdin: input ? Buffer.from(input) : undefined, stdout: 'pipe', stderr: 'pipe' });
  if (r.exitCode) throw Error(`${cmd.join(' ')} failed: ${r.stderr.toString()}`);
  return r.stdout.toString().trim();
};
if (run(['git', 'status', '--porcelain', '--', 'experiments'])) throw Error('experiments/ has uncommitted changes; commit before syncing');
const head = run(['git', 'rev-parse', 'HEAD']);
const bundle = `/tmp/dre-experiments-${head.slice(0, 12)}.bundle`;
run(['git', 'bundle', 'create', bundle, 'HEAD']);
run(['scp', '-q', bundle, `${host}:${bundle}`]);
const script = `set -e
if [ ! -d ${path}/.git ]; then mkdir -p ${path} && git -C ${path} init -q; fi
git -C ${path} fetch -q ${bundle} HEAD
git -C ${path} reset -q --hard FETCH_HEAD
rm -f ${bundle}
git -C ${path} rev-parse HEAD`;
const remoteHead = run(['ssh', '-o', 'ConnectTimeout=15', host, 'bash -s'], script);
if (remoteHead !== head) throw Error(`host checkout at ${remoteHead}, expected ${head}`);
console.log(JSON.stringify({ host, path, head }));
