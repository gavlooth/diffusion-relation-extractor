"""One read-only GPU profile of the running build's replay and validation prefix.

Run under the GPU lock, with PYTHONPATH set to the exact model source copy.
The replay update changes only in-memory weights, after inference has run on
unchanged weights. No training driver, validation report, or snapshot is written.
"""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
import cProfile
from functools import wraps
import json
from pathlib import Path
import pstats
import re
import time
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity as Activity, profile, record_function

from dre import model as model_module
from dre.circuit import queries, transfer
from dre.data.documents import DocumentPreparer, TrustedFacts, native_label_indices
from dre.data.hardest import read_batch_file, read_documents
from dre.data.packing import PackingLimits
from dre.data.tokenizer import Tokenizer
from dre.extract import reverse
from dre.extract.engine import Extractor
from dre.extract.run import Ontology, load_cohort
from dre.head import rules
from dre.train import objective, update
from dre.train.negatives import CheckedNegatives


class PrefixComplete(Exception):
    pass


class Measure:
    def __init__(self):
        self.spans = defaultdict(lambda: [0, 0.0, 0.0])
        self.stack = []
        self.active = True
        self.reads = None
        self.steps = []
        self.step_profiles = []

    @contextmanager
    def scope(self, name):
        if not self.active:
            yield
            return
        with record_function(f'dre:{name}'):
            started = time.perf_counter()
            child = [0.0]
            self.stack.append(child)
            try:
                yield
            finally:
                elapsed = time.perf_counter() - started
                self.stack.pop()
                if self.stack:
                    self.stack[-1][0] += elapsed
                stat = self.spans[name]
                stat[0] += 1
                stat[1] += elapsed
                stat[2] += elapsed - child[0]

    def wrap(self, original, name):
        @wraps(original)
        def traced(*args, **kwargs):
            with self.scope(name):
                return original(*args, **kwargs)
        return traced

    def read(self, original, name):
        @wraps(original)
        def counted(tensor, *args, **kwargs):
            if self.reads is None:
                return original(tensor, *args, **kwargs)
            key = f'{tensor.device.type}:{name}'
            started = time.perf_counter()
            try:
                return original(tensor, *args, **kwargs)
            finally:
                stat = self.reads[key]
                stat[0] += 1
                stat[1] += time.perf_counter() - started
        return counted

    def patch_calls(self, stack):
        for owner, names in (
            (reverse.ReverseProcess, ('prepare_call', 'apply_openings', 'refine')),
            (model_module.RelationExtractor, ('encode', 'denoise', 'count_inputs')),
            (reverse, ('condition_pass', 'sample', 'slot_queries', 'proposal_log_probabilities',
                       'retry_held_values', 'revision_inputs', 'chosen_scopes', 'pool_spans')),
            (rules, ('condition_pass', 'slot_queries')),
            (queries, ('condition_pass',)),
            (transfer.Transfer, ('_chunked', 'normalisers')),
            (transfer, ('log_product',)),
        ):
            for name in names:
                operation = 'transfer_messages' if name == '_chunked' else name
                stack.enter_context(patch.object(owner, name, self.wrap(getattr(owner, name), operation)))


def python_summary(stats):
    def row(key, values):
        path, line, name = key
        marker = '/dre/'
        if marker in path:
            path = 'dre/' + path.split(marker, 1)[1]
        primitive, calls, own, total, _callers = values
        return dict(path=path, line=line, name=name, calls=calls, primitive=primitive, self_s=own, total_s=total)

    rows = [row(key, values) for key, values in stats.stats.items()]
    repo = [r for r in rows if r['path'].startswith('dre/')]
    return dict(dre_python_self_s=sum(r['self_s'] for r in repo),
                dre_python_top=sorted(repo, key=lambda r: r['self_s'], reverse=True)[:20],
                python_native_top=sorted(rows, key=lambda r: r['self_s'], reverse=True)[:20])


def trace_events(path):
    """Stream Kineto's traceEvents array without holding the CPU trace in memory."""
    decoder = json.JSONDecoder()
    with path.open() as stream:
        for line in stream:
            if '"traceEvents"' in line:
                break
        else:
            raise ValueError(f'no traceEvents in {path}')
        pending = line.split('[', 1)[1]
        while True:
            pending = pending.lstrip(' ,\t\r\n')
            if pending.startswith(']'):
                return
            if pending:
                try:
                    event, end = decoder.raw_decode(pending)
                except json.JSONDecodeError:
                    pass
                else:
                    yield event
                    pending = pending[end:]
                    continue
            line = stream.readline()
            if not line:
                raise ValueError(f'incomplete trace: {path}')
            pending += line


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            a, b = merged[-1]
            merged[-1] = (a, max(b, end))
        else:
            merged.append((start, end))
    return merged


def overlap(a, b):
    i = j = 0
    duration = 0.0
    while i < len(a) and j < len(b):
        start, end = a[i]
        other_start, other_end = b[j]
        duration += max(0.0, min(end, other_end) - max(start, other_start))
        if end <= other_end:
            i += 1
        else:
            j += 1
    return duration


def top(totals, counts, limit):
    return [dict(name=name, seconds=elapsed / 1e6, count=counts[name])
            for name, elapsed in totals.most_common(limit)]


def trace_summary(path, wall_s):
    ranges = defaultdict(list)
    kernels, device = [], []
    launch_times, sync_times = [], []
    times = defaultdict(Counter)
    counts = defaultdict(Counter)
    for event in trace_events(path):
        if event.get('ph') != 'X':
            continue
        start, duration = event['ts'], event['dur']
        end = start + duration
        category, name = event.get('cat'), event['name']
        if category == 'user_annotation' and name.startswith('dre:'):
            ranges[name[4:]].append((start, end))
        elif category in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            device.append((start, end))
            if category == 'kernel':
                kernels.append((start, end))
        elif category in ('cuda_runtime', 'cuda_driver'):
            if 'Launch' in name:
                launch_times.append(start)
            if 'Synchronize' in name:
                sync_times.append((start, end))
        if category in ('kernel', 'cuda_runtime', 'cuda_driver', 'cpu_op'):
            times[category][name] += duration
            counts[category][name] += 1
    if not kernels or not ranges or not counts['cpu_op']:
        raise ValueError(f'missing CUDA kernels, CPU ops or annotations in {path}')
    kernel_union, gpu_union, sync_union = (merge(rows) for rows in (kernels, device, sync_times))
    launch_times.sort()
    kernels.sort()
    kernel_starts = [start for start, _ in kernels]
    sync_starts = sorted(start for start, _ in sync_times)

    def starting_in(starts, spans):
        return sum(bisect_left(starts, end) - bisect_left(starts, start) for start, end in spans)

    ranges = {name: merge(intervals) for name, intervals in ranges.items()}
    # Device work executed during the CPU scope, not necessarily launched by it.
    phases = {}
    for name, spans in ranges.items():
        seconds = sum(t - s for s, t in spans) / 1e6
        device_s = overlap(spans, gpu_union) / 1e6
        phases[name] = dict(seconds=seconds, device_overlap_s=device_s,
                            kernel_overlap_s=overlap(spans, kernel_union) / 1e6,
                            runtime_sync_overlap_s=overlap(spans, sync_union) / 1e6,
                            runtime_sync_calls=starting_in(sync_starts, spans),
                            kernel_starts=starting_in(kernel_starts, spans))
        if name.startswith('inference_call_'):
            phases[name]['call_split_s'] = {
                part: overlap(spans, ranges.get(part, [])) / 1e6
                for part in ('prepare_call', 'apply_openings', 'refine')
            }
        elif name == 'train_own_trajectory':
            phases[name]['operation_split_s'] = {
                part: overlap(spans, intervals) / 1e6
                for part, intervals in ranges.items() if not part.startswith(('train_', 'workload'))
            }
    busy = sum(t - s for s, t in gpu_union) / 1e6
    return dict(device_busy_s=busy, device_busy_pct=100 * busy / wall_s,
                kernel_busy_s=sum(t - s for s, t in kernel_union) / 1e6,
                kernel_executions=len(kernels), launch_api_calls=len(launch_times),
                runtime_sync_s=sum(t - s for s, t in sync_union) / 1e6, phases=phases,
                top_cuda_kernels=top(times['kernel'], counts['kernel'], 15),
                top_cuda_runtime=top(times['cuda_runtime'], counts['cuda_runtime'], 12),
                top_cuda_driver=top(times['cuda_driver'], counts['cuda_driver'], 12),
                top_cpu_ops=top(times['cpu_op'], counts['cpu_op'], 15))


def capture(name, out, run):
    cpu = cProfile.Profile()
    measured = Measure()
    activities = [Activity.CPU, Activity.CUDA]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with profile(activities=activities, experimental_config=torch._C._profiler._ExperimentalConfig(trace_only=True)) as trace:
        with ExitStack() as patches:
            measured.patch_calls(patches)
            started = time.perf_counter()
            with cpu, measured.scope('workload'):
                result = run(measured, patches, trace, cpu)
                torch.cuda.synchronize()
            wall_s = time.perf_counter() - started
            memory = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    print(f'{name}: captured {wall_s:.3f}s; exporting trace', flush=True)
    path = out / f'{name}.trace.json'
    trace.export_chrome_trace(str(path))
    del trace
    stats = pstats.Stats(cpu)
    for step in measured.step_profiles:
        stats.add(step)
    result.update(wall_s=wall_s, memory_bytes=memory, spans=dict(measured.spans),
                  **python_summary(stats), **trace_summary(path, wall_s - result.get('untraced_rollout_s', 0.0)))
    (out / f'{name}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'{name}: result {out / (name + ".json")}', flush=True)


def inference(args, model, tokenizer, options, out):
    documents, _, cohort = load_cohort(args.cohort)
    record = max(documents, key=lambda doc: len(tokenizer.encode(doc['text'])))
    tokens = len(tokenizer.encode(record['text']))
    labels = Ontology(model.config).allowed_relations(record['source'])
    model.eval()
    torch.set_num_threads(4)  # dre.extract.run default
    with torch.no_grad():
        relations = model.encode_relations(model.config['ontology']['relations'], tokenizer)
    observer = rules.RetryCounts()

    def run(measured, patches, trace, cpu):
        engine = Extractor(model, tokenizer, options, relations=relations,
                           retry_observer=measured.wrap(observer, 'validation_retry_diagnostics'))
        process_type = reverse.ReverseProcess
        original_step = process_type.step
        original_init = process_type.__init__

        @wraps(original_init)
        def only_first_trajectory(process, *pos, **kw):
            if measured.steps:
                raise PrefixComplete
            return original_init(process, *pos, **kw)

        @wraps(original_step)
        def measure_step(process):
            number = len(measured.steps) + 1
            if number > args.inference_calls:
                raise PrefixComplete
            cpu.disable()
            per_step = cProfile.Profile()
            measured.reads = defaultdict(lambda: [0, 0.0])
            started = time.perf_counter()
            with per_step, measured.scope(f'inference_call_{number}'):
                result = original_step(process)
            elapsed = time.perf_counter() - started
            stats = pstats.Stats(per_step)
            measured.steps.append(dict(call=number, before_slots=result[0].births.first_newborn_id,
                                       slots=len(result[0].drawn), seconds=elapsed,
                                       reads=dict(measured.reads), last=result[0].births.last,
                                       python_self_s=python_summary(stats)['dre_python_self_s']))
            measured.step_profiles.append(stats)
            measured.reads = None
            cpu.enable()
            return result

        patches.enter_context(patch.object(process_type, '__init__', only_first_trajectory))
        patches.enter_context(patch.object(process_type, 'step', measure_step))
        for name in ('tolist', 'cpu', 'item', '__bool__', '__int__', '__float__', '__index__'):
            patches.enter_context(patch.object(torch.Tensor, name, measured.read(getattr(torch.Tensor, name), name)))
        try:
            engine.extract_document(record, labels)
        except PrefixComplete:
            pass
        return dict(document=record['id'], tokens=tokens, cohort=cohort['sha256'],
                    trajectories_configured=model.config['guidance']['readout_trajectories'], steps=measured.steps,
                    validation_retry_counts=observer.report)

    capture('inference', out, run)


def training(args, model, tokenizer, options, checkpoint, out):
    labels = native_label_indices(model.config)
    trusted = TrustedFacts(options['trusted_inventory'], labels) if options.get('trusted_inventory') else None
    if trusted is not None and trusted.sha256 != options['trusted_inventory_sha256']:
        raise ValueError('replay trusted inventory differs from the training inventory')
    prepare = DocumentPreparer(tokenizer, labels, model.config['train']['max_document_tokens'], trusted)
    batch = read_batch_file(args.batch)
    documents = read_documents(batch.documents[:args.training_documents], prepare)
    checked = options.get('checked_training_negatives')
    negatives = None if checked is None else CheckedNegatives(checked['path'], checked['sha256'], model.config)
    trainer = update.Trainer(model, tokenizer, options, PackingLimits(**checkpoint['packing']), checkpoint['total_steps'],
                             checkpoint['next_step'], checkpoint['seed'], negatives, profile=True)
    trainer.restore(checkpoint)
    if trainer.empty_extra_weight is None:
        # The checkpoint predates the stored weight: take the loader's estimate, as training's resume does.
        trainer.empty_extra_weight = update.empty_extra_weight_at(checkpoint['loader'], prepare)
    print('training: prepared', [(doc.record['id'], doc.token_count, doc.fully_labelled) for doc in documents], flush=True)

    def run(measured, patches, trace, cpu):
        timing = update.Timings
        activity = [Activity.CPU, Activity.CUDA]
        refine = reverse.ReverseProcess.refine
        original_rollout = objective.own_rollout
        own = False
        completed = 0
        profiled_calls = 0
        pause = 0.0
        pause_started = None

        class PhaseTimes(timing):
            @contextmanager
            def __call__(self, name):
                with measured.scope(f'train_{name}'), super().__call__(name):
                    yield

        @wraps(refine)
        def count_calls(process, frame, prepared):
            nonlocal completed, profiled_calls, pause_started
            found = refine(process, frame, prepared)
            if own:
                completed += 1
                if measured.active:
                    profiled_calls += 1
                if completed == args.rollout_calls:
                    torch.cuda.synchronize()
                    pause_started = time.perf_counter()
                    trace.toggle_collection_dynamic(False, activity)
                    measured.active = False
                    cpu.disable()
            return found

        @wraps(original_rollout)
        def roll(*pos, **kw):
            nonlocal own, completed, pause_started, pause
            own, completed = True, 0
            try:
                return original_rollout(*pos, **kw)
            finally:
                own = False
                if pause_started is not None:
                    torch.cuda.synchronize()
                    trace.toggle_collection_dynamic(True, activity)
                    cpu.enable()
                    measured.active = True
                    pause += time.perf_counter() - pause_started
                    pause_started = None

        patches.enter_context(patch.object(update, 'Timings', PhaseTimes))
        patches.enter_context(patch.object(objective, 'own_rollout', roll))
        patches.enter_context(patch.object(reverse.ReverseProcess, 'refine', count_calls))
        result = trainer.update(documents)
        if result['dropped_documents']:
            raise RuntimeError(f'replay dropped documents: {result["oom_dropped_record_ids"]}')
        return dict(batch=str(args.batch), quantity=batch.quantity, requested_documents=len(documents),
                    document_ids=[doc.record['id'] for doc in documents], profiled_rollout_calls=profiled_calls,
                    untraced_rollout_s=pause, update=result)

    capture('training', out, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'batch', 'cohort', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--memory-fraction', type=float, required=True)
    parser.add_argument('--inference-calls', type=int, default=10)
    parser.add_argument('--training-documents', type=int, default=4)
    parser.add_argument('--rollout-calls', type=int, default=8, help='maximum traced rollout calls per microbatch')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    checkpoint = torch.load(args.checkpoint, weights_only=False, mmap=True, map_location='cpu')
    config, options = checkpoint['config'], checkpoint['options']
    tokenizer = Tokenizer(options['tokenizer'])
    torch.manual_seed(config['train']['sampling_seed'])
    model = model_module.RelationExtractor(config)
    model.load_state_dict(checkpoint['model'])
    training_threads = torch.get_num_threads()
    model.to('cuda')
    print(json.dumps(dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                          next_step=checkpoint['next_step'], memory_fraction=args.memory_fraction,
                          threads=torch.get_num_threads(), readout_trajectories=config['guidance']['readout_trajectories'])), flush=True)
    inference(args, model, tokenizer, options, args.output)
    torch.set_num_threads(training_threads)
    torch.cuda.empty_cache()
    training(args, model, tokenizer, options, checkpoint, args.output)


if __name__ == '__main__':
    main()
