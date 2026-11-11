// bun fit.mjs --train PREFIX --eval PREFIX [--eval PREFIX2 ...] --output result.json [--eval-ids ids.json] [--threads N]
// Fits the frozen-feature pair probe once per seed (seeds run concurrently, each with N worker threads) and
// scores gold-entity relation triples on every eval export, next to an entity-type label-prior baseline.
// With --eval-ids, each eval export is scored twice: on all its documents and on the listed documents only.
import { PROTOCOL, SEEDS, bestThreshold, fit, identity, labelIndex, loadExport, prepareDocuments, rowStatistics,
  scoreTriples, seedSummary, splitTraining, typePriorScorer } from './probe.mjs';

export async function loadStudy({ train, evals, evalIds = null }) {
  const { metadata: trainMetadata, rows: trainRows } = await loadExport(train), hidden = trainMetadata.hidden;
  const statistics = rowStatistics(trainRows, hidden);
  const trainDocuments = prepareDocuments(trainMetadata, trainRows, statistics);
  const provenance = metadata => ({ model_sha256: metadata.model_sha256, records_sha256: metadata.records_sha256 });
  const { fit: fitDocuments, dev: devDocuments } = splitTraining(trainDocuments);
  const wanted = evalIds && new Set(evalIds.map(identity)), trainIdentities = new Set(trainDocuments.map(identity));
  const evaluations = [];
  for (const prefix of evals) {
    const { metadata, rows } = await loadExport(prefix);
    if (metadata.hidden !== hidden || metadata.model_sha256 !== trainMetadata.model_sha256) throw new Error(`${prefix} comes from a different model or width than ${train}`);
    const all = prepareDocuments(metadata, rows, statistics);
    const inTraining = documents => documents.filter(doc => trainIdentities.has(identity(doc))).length;
    evaluations.push({ prefix, ...provenance(metadata), documents: all, listed: null, also_in_training: inTraining(all) });
    if (!wanted) continue;
    const documents = all.filter(doc => wanted.has(identity(doc)));
    const found = new Set(documents.map(identity)), skipped = new Map(metadata.skipped.map(doc => [identity(doc), doc.reason]));
    const missing = evalIds.filter(doc => !found.has(identity(doc))).map(doc => ({ ...doc, reason: skipped.get(identity(doc)) ?? 'not in export' }));
    evaluations.push({ prefix, ...provenance(metadata), documents, listed: { requested: evalIds.length, scored: documents.length, missing }, also_in_training: inTraining(documents) });
  }
  const maxEntities = Math.max(1, ...[trainDocuments, ...evaluations.map(evaluation => evaluation.documents)].flat().map(doc => doc.entities.length));
  return { trainProvenance: provenance(trainMetadata), trainDocuments, fitDocuments, devDocuments, index: labelIndex(trainDocuments), evaluations, hidden, maxEntities };
}
export function runSeed(study, seed, threads, log = () => {}) {
  const started = Date.now();
  const result = fit(study.fitDocuments, study.devDocuments, study.index, seed, { hidden: study.hidden, maxEntities: study.maxEntities, threads, log });
  try {
    const evaluations = study.evaluations.map(evaluation => scoreTriples(result.scorer, evaluation.documents, study.index, result.threshold));
    return { seed, best_epoch: result.best_epoch, held_out_f1: result.dev_f1, threshold: result.threshold, history: result.history, evaluations, seconds: (Date.now() - started) / 1000 };
  } finally { result.probe.close(); }
}
function runSeedInWorker(request) {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./seed-worker.mjs', import.meta.url).href);
    worker.onmessage = ({ data }) => {
      if (data.log) return console.error(data.log);
      worker.terminate();
      data.error ? reject(new Error(`seed ${request.seed}: ${data.error}`)) : resolve(data.result);
    };
    worker.onerror = event => { worker.terminate(); reject(event.error ?? new Error(event.message)); };
    worker.postMessage(request);
  });
}
function parseArguments(argv) {
  const result = { eval: [] };
  for (let i = 0; i < argv.length; i += 2) {
    const [key, value] = [argv[i], argv[i + 1]];
    if (value === undefined) throw new Error(`${key} needs a value`);
    if (key === '--eval') result.eval.push(value);
    else if (['--train', '--output', '--eval-ids', '--threads'].includes(key)) {
      if (Object.hasOwn(result, key.slice(2))) throw new Error(`duplicate option ${key}`);
      result[key.slice(2)] = value;
    } else throw new Error(`unknown option ${key}`);
  }
  if (!result.train || !result.eval.length || !result.output) throw new Error('usage: fit.mjs --train PREFIX --eval PREFIX [--eval PREFIX ...] --output result.json [--eval-ids ids.json] [--threads N]');
  return result;
}
const goldTriples = documents => documents.reduce((sum, doc) => sum + doc.labels.reduce((n, labels) => n + (labels?.length ?? 0), 0), 0);

if (import.meta.main) {
  const started = Date.now(), args = parseArguments(Bun.argv.slice(2));
  const threads = Number(args.threads ?? Math.max(1, Math.floor(navigator.hardwareConcurrency / SEEDS.length) - 1));
  if (!Number.isInteger(threads) || threads < 1) throw new Error('--threads must be a positive integer');
  const evalIds = args['eval-ids'] ? await Bun.file(args['eval-ids']).json() : null;
  if (evalIds && (!Array.isArray(evalIds) || evalIds.some(doc => !doc.source || !doc.language || !doc.id))) throw new Error('--eval-ids must be a JSON list of {source, language, id}');
  const request = { train: args.train, evals: args.eval, evalIds };
  const study = await loadStudy(request);
  console.error(`training ${study.fitDocuments.length} documents, holding out ${study.devDocuments.length}, ${study.index.size} labels, ${SEEDS.length} seeds x ${threads} threads`);
  const seedRuns = Promise.all(SEEDS.map(seed => runSeedInWorker({ ...request, seed, threads })));
  const prior = typePriorScorer(study.fitDocuments, study.index), priorThreshold = bestThreshold(prior.scorer, study.devDocuments, study.index);
  const seeds = await seedRuns;
  const evaluations = study.evaluations.map((evaluation, e) => ({
    prefix: evaluation.prefix, model_sha256: evaluation.model_sha256, records_sha256: evaluation.records_sha256,
    documents: evaluation.documents.length, documents_also_in_training: evaluation.also_in_training,
    eval_ids: evaluation.listed,
    gold_triples: goldTriples(evaluation.documents),
    probe: { mean_over_seeds: seedSummary(seeds.map(run => run.evaluations[e])), seeds: seeds.map(run => ({ seed: run.seed, ...run.evaluations[e] })) },
    type_prior_baseline: scoreTriples(prior.scorer, evaluation.documents, study.index, priorThreshold.threshold),
  }));
  const output = {
    format: 'body-probe-result-v1', protocol: { ...PROTOCOL, threads_per_seed: threads },
    train: { prefix: args.train, ...study.trainProvenance,
      hidden: study.hidden, documents: study.trainDocuments.length, fit_documents: study.fitDocuments.length, held_out_documents: study.devDocuments.length,
      labels: [...study.index.keys()], gold_triples: goldTriples(study.trainDocuments) },
    seeds: seeds.map(({ evaluations: _, ...run }) => run),
    type_prior_baseline: { keyed_by: prior.keyed_by, keys: prior.keys, threshold: priorThreshold.threshold, held_out_f1: priorThreshold.f1 },
    evaluations, elapsed_seconds: (Date.now() - started) / 1000,
  };
  await Bun.write(args.output, JSON.stringify(output, null, 2) + '\n');
  for (const evaluation of evaluations) {
    const { f1, precision, recall } = evaluation.probe.mean_over_seeds.overall, base = evaluation.type_prior_baseline.overall;
    console.log(`${evaluation.prefix}${evaluation.eval_ids ? ' (listed documents)' : ''}: probe P ${precision.mean.toFixed(3)} R ${recall.mean.toFixed(3)} F1 ${f1.mean.toFixed(3)} [${f1.min.toFixed(3)}, ${f1.max.toFixed(3)}]; type prior F1 ${base.f1.toFixed(3)}`);
  }
  console.log(`${args.output} (${output.elapsed_seconds.toFixed(0)}s)`);
}
