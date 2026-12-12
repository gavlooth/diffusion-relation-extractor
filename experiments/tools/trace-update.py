"""Run one scratch replay under the selected checkout; stdout is the trace protocol."""

import argparse
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from functools import wraps
from hashlib import sha256
import math
import json
from pathlib import Path
import time

import torch

from dre.circuit import draws
from dre.data.documents import DocumentPreparer, TrustedFacts, native_label_indices
from dre.data.hardest import read_batch_file, read_documents
from dre.data.packing import PackingLimits, plan_training_batch
from dre.data.tokenizer import Tokenizer, check_tokenizer
from dre.extract import reverse
from dre.head import rules
from dre.head.relation import RelationDefinitionPool
from dre.model import RelationExtractor
from dre.train import corruption, objective, update
from dre.train.negatives import CheckedNegatives


def encoded(value):
    if isinstance(value, torch.Tensor):
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        return {'dtype': str(value.dtype), 'shape': list(value.shape), 'sha256': sha256(data).hexdigest()}
    if is_dataclass(value):
        return {f.name: encoded(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: encoded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encoded(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def emit(topic, **values):
    print(json.dumps({'topic': topic, **encoded(values)}, allow_nan=False, separators=(',', ':')), flush=True)


def patch(owner, name, hook):
    original = getattr(owner, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        return hook(original, *args, **kwargs)

    setattr(owner, name, wrapped)


def state(process, row):
    count = process.counts[row]
    result = {name: getattr(process.state, name)[row, :count] for name in ('values', 'supplied')}
    soft = process.state.soft
    result['soft'] = None if soft is None else {f.name: getattr(soft, f.name)[row, :count] for f in fields(soft)}
    for name in ('keep_memory', 'keep_fresh', 'keep_decisions', 'retry_values', 'retry_fields', 'retry_accepted'):
        result[name] = getattr(process, name)[row, :count]
    result.update(document_memory=process.document_memory[row], level=process.levels[row], slot_count=count,
                  previous_actions=process.previous_actions[row], exit=process.exits[row],
                  capacity=process.capacity_reached[row], context=process.contexts[row])
    return result


def rng_cursor(generator):
    # CPU MT19937 state includes the cursor and cached normal draws. Model streams use CPU generators on both devices.
    return generator.get_state()


class Trace:
    def __init__(self):
        self.order = []
        self.occurrences = {}
        self.current = None
        self.phase = 'attached'
        self.microbatch = -1
        self.paths = None
        self.path_choices = None
        self.specs = None

    @contextmanager
    def scope(self, phase, current=None):
        previous = self.phase, self.current
        self.phase, self.current = phase, current
        try:
            yield
        finally:
            self.phase, self.current = previous

    def row(self, quantity, process, row, call=None, **values):
        key = process.seeds[row]
        emit('row', row=self.occurrences[key], key=str(key), phase=self.phase,
             call=process.calls[row] + 1 if call is None else call, quantity=quantity, **values)

    def install(self, device):
        patch(RelationDefinitionPool, 'forward', self.relation_definitions)
        patch(objective, 'encode_microbatch', self.encode_microbatch)
        patch(objective, 'own_rollout', self.rollout)
        patch(objective, '_save_rollout_rows', self.save)
        if hasattr(objective, '_clock_targets'):
            patch(objective, '_clock_targets', self.clock)
        patch(reverse.ReverseProcess, 'prepare_call', self.prepare)
        patch(reverse.ReverseProcess, 'apply_openings', self.open)
        patch(reverse.ReverseProcess, 'refine', self.refine)
        patch(reverse, 'retry_held_values', self.retry)
        patch(rules, 'sample', self.sample)
        patch(draws, '_cpu_paths', self.cpu_paths)
        patch(draws, 'categorical', self.categorical)
        patch(draws, '_draw_plan', self.draw_plan)
        if device.type == 'cuda':
            from dre.circuit import draws_cuda
            patch(draws_cuda, 'paths', self.cuda_paths)
        patch(update, 'batch_objective', self.attached)
        patch(objective.BatchObjective, 'flows', self.flows)
        if hasattr(objective, '_score_probe'):
            patch(objective, '_score_probe', self.stop_probe)

    def relation_definitions(self, run, pool, tokens, ids, count):
        pooled = run(pool, tokens, ids, count)
        emit('relation definitions', tokens=tokens, pooled=pooled)
        return pooled

    def encode_microbatch(self, run, *args, **kwargs):
        result = run(*args, **kwargs)
        self.microbatch += 1
        self.order = result[1]
        emit('microbatch', microbatch=self.microbatch, quantity='order', rows=self.order)
        return result

    def rollout(self, run, process, draws_, documents, *args, **kwargs):
        self.occurrences = dict(zip(process.seeds, self.order, strict=True))
        if len(self.occurrences) != process.rows:
            raise ValueError('draw keys must identify distinct rows within a physical batch')
        for seed, row in zip(process.seeds, self.order, strict=True):
            for i in range(1, process.model.config['guidance']['readout_trajectories']):
                self.occurrences[reverse.random_key(seed, 'stop sibling', i)] = row
        with self.scope('own'):
            for row, draw in enumerate(draws_):
                self.row('corruption', process, row, call=0, draw=encoded(draw) | {'key': str(draw.key)})
            result = run(process, draws_, documents, *args, **kwargs)
            keep, revisions, calls = result
            for row in range(process.rows):
                self.row('retained', process, row, call=process.calls[row], state=state(process, row),
                         rng=rng_cursor(process.generators[row]), count_history=process.count_history[row],
                         keep_history=keep[row], revision_history=revisions[row], rollout_calls=calls[row])
            return result

    def save(self, run, full, process, owners, selected):
        result = run(full, process, owners, selected)
        for row in selected:
            owner = owners[row]
            self.row('candidate', full, owner, call=full.calls[owner], state=state(full, owner),
                     rng=rng_cursor(full.generators[owner]), count_history=full.count_history[owner])
        return result

    def clock(self, run, *args, **kwargs):
        with self.scope('clock'):
            return run(*args, **kwargs)

    def stop_probe(self, run, *args, **kwargs):
        with self.scope('stop sibling'):
            return run(*args, **kwargs)

    def prepare(self, run, process, *args, **kwargs):
        result = run(process, *args, **kwargs)
        advantage = result.stop_advantage if hasattr(result, 'stop_advantage') else -result.stop_logits
        for row in range(process.rows):
            self.row('pre-stop', process, row, count_log_probabilities=result.count_log_probabilities[row],
                     decision_scalars=result.decision_scalars[row], next_level=result.next_levels[row].item(),
                     stop_advantage=advantage[row].item(), opening=result.decisions[row],
                     birth=result.births[row])
        return result

    def open(self, run, process, prepared, *args, **kwargs):
        with self.scope(self.phase, process):
            return run(process, prepared, *args, **kwargs)

    def retry(self, run, call, evidence, scopes, streams, *args, **kwargs):
        process = self.current
        for row, scope in enumerate(scopes):
            if scope is not None:
                self.row('revision request', process, row, scope=scope)
        result = run(call, evidence, scopes, streams, *args, **kwargs)
        for row, retry in enumerate(result[0] if isinstance(result, tuple) else result):
            if retry is not None:
                self.row('revision', process, row, result=retry)
        return result

    def refine(self, run, process, frame, prepared, *args, **kwargs):
        calls = list(process.calls)
        with self.scope(self.phase, process):
            for row, generator in enumerate(process.generators):
                if not process.done[row]:
                    self.row('rng before', process, row, rng=rng_cursor(generator))
            result = run(process, frame, prepared, *args, **kwargs)
            for row, call in enumerate(calls):
                if process.calls[row] != call:
                    count = process.counts[row]
                    self.row('refined', process, row, call=call + 1, rng=rng_cursor(process.generators[row]),
                             committed=process.previous_actions[row][1], revisions=process.previous_actions[row][2],
                             changed=frame.state.values[row, :count] != process.state.values[row, :count],
                             state=state(process, row))
        return result

    def categorical(self, run, *args, **kwargs):
        value = run(*args, **kwargs)
        if self.path_choices is not None:
            self.path_choices.append(int(value.item()))
        return value

    def draw_plan(self, run, pass_):
        result = run(pass_)
        self.specs = result[-1]
        return result

    def cpu_paths(self, run, *args, **kwargs):
        self.path_choices = []
        for path in run(*args, **kwargs):
            self.paths.append((path, self.path_choices))
            self.path_choices = []
            yield path
        self.path_choices = None

    def cuda_paths(self, run, pass_, *args, **kwargs):
        path = run(pass_, *args, **kwargs)
        for count, values in zip(pass_.call.counts, path.cpu().tolist(), strict=True):
            leaves = [None if values[at] < 0 else list(zip(values[at:at+15:3], values[at+1:at+15:3],
                                                           values[at+2:at+15:3], strict=True))
                      for at in range(1, 1 + 15 * count, 15)]
            self.paths.append((leaves, None))
        return path

    def sample(self, run, pass_, streams, *args, **kwargs):
        process = self.current
        if process is None:
            return run(pass_, streams, *args, **kwargs)
        self.paths = []
        result = run(pass_, streams, *args, **kwargs)
        samples = getattr(result, 'samples', result)
        paths = self.paths or [([], None) for _ in samples]
        self.paths = None
        for row, ((path, choices), stream, sample) in enumerate(zip(paths, streams, samples, strict=True)):
            if not path:
                continue
            # Positive slots reserve the program entry positions even when not scripted.
            # Report actual path reads separately from the later field-batched value reads.
            cursor, read, reserved = [], [0], [0]
            value_reads = [[] for _ in range(5)]

            def value_positions(field, code, base, at):
                kind, *args = self.specs[code // 3]
                if kind in ('point', 'token') or kind == 'aliases' and not args[1] and len(args[0]) == 1:
                    return
                value_reads[field].append([base + at, base + at + 1]
                                          if field and pass_.call.byte_source.shape[2] > 1 else [base + at])

            for q in reversed(range(len(path))):
                base = 1 + q * 24
                leaf = path[q]
                read.append(base)
                reserved.append(base)
                pos = 1
                if leaf is not None:
                    program = pass_.inputs.programs[q]
                    scripted = program is not None and row in program.row_documents
                    if scripted:
                        read.append(base + pos)
                    reserved.append(base + pos)
                    pos += 1
                    for first in (3, 1):
                        if scripted:
                            read.append(base + pos)
                        reserved.extend((base + pos, base + pos + 1))
                        read.append(base + pos + 1)
                        pos += 2
                        tail = []
                        for field, (code, _, at) in enumerate(leaf[first:first + 2], first):
                            value_positions(field, code, base, at)
                            tail.extend(range(base + at, base + at + code % 3))
                            pos = at + code % 3
                        reserved.extend([*tail, base + pos])
                        read.append(base + pos)
                        pos += 1
                    if scripted:
                        read.append(base + pos)
                    reserved.append(base + pos)
                    code, _, at = leaf[0]
                    idx = list(range(base + at, base + at + code % 3))
                    value_positions(0, code, base, at)
                    reserved.extend(idx)
                    pos = at + code % 3
                if q:
                    read.append(base + pos)
                    reserved.append(base + pos)
                    pos += 1
                cursor.append([q, pos])
            self.row('uniforms', process, row, stream=stream, path_reads=read,
                     value_reads=[list(reversed(values)) for values in value_reads], reserved=reserved, cursor=cursor)
            self.row('latent path', process, row, leaves=path, choices=choices)
            self.row('token/byte draws', process, row, sample=sample)
        return result

    def attached(self, run, *args, **kwargs):
        result = run(*args, **kwargs)
        for row, occurrence in enumerate(self.order):
            emit('row', row=occurrence, key=None, phase='attached loss', call=result.metrics['exposure_calls'][row] + 1,
                 quantity='loss terms', terms={k: v[row].item() for k, v in vars(result.terms).items()})
        emit('microbatch', microbatch=self.microbatch, quantity='loss', loss=result.loss.item(),
             auxiliary={k: v for k, v in result.keep.items()})
        return result

    def flows(self, run, *args, **kwargs):
        value = run(*args, **kwargs)
        emit('microbatch', microbatch=self.microbatch, quantity='flows', value=value)
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--roster', required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--draw-keys', type=Path, help='JSON list of unsigned 64-bit key strings in roster order')
    parser.add_argument('--max-calls', type=int)
    parser.add_argument('--all-own', action='store_true')
    parser.add_argument('--time', action='store_true')
    parser.add_argument('--deterministic', choices=('warn', 'strict'))
    args = parser.parse_args()
    if args.time and (args.draw_keys is not None or args.seed is not None or args.max_calls is not None or args.all_own):
        parser.error('--time uses the frozen checkpoint options and seed; only --step changes')
    snapshot = torch.load(args.checkpoint, weights_only=False, mmap=True, map_location='cpu')
    config, options = snapshot['config'], dict(snapshot['options'])
    if args.max_calls is not None:
        options['max_calls'] = args.max_calls
    if args.all_own:
        options.update(exposure_own_probability=1., exposure_warmup_updates=0)
    seed = snapshot['seed'] if args.seed is None else args.seed
    device = torch.device(args.device)
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=args.deterministic == 'warn')
    if device.type == 'cpu':
        # AArch64 oneDNN cannot compile the grouped wavelet convolution on the replay host.
        torch.backends.mkldnn.enabled = False
        # Use the same eager encoder arithmetic in both CPU workers, without a CPU Inductor build.
        from dre.encoder import grassmann
        grassmann._pair_mean = grassmann._pair_mean._torchdynamo_orig_callable
    tokenizer = Tokenizer(args.tokenizer)
    check_tokenizer(tokenizer, config)
    labels = native_label_indices(config)
    trusted = TrustedFacts(options['trusted_inventory'], labels) if options.get('trusted_inventory') else None
    if trusted is not None and trusted.sha256 != options['trusted_inventory_sha256']:
        raise ValueError('trusted inventory differs from the frozen checkpoint')
    checked = options.get('checked_training_negatives')
    negatives = None if checked is None else CheckedNegatives(checked['path'], checked['sha256'], config)
    preparer = DocumentPreparer(tokenizer, labels, config['train']['max_document_tokens'], trusted)
    documents = read_documents(read_batch_file(args.roster).documents, preparer)
    keys = None if args.draw_keys is None else [int(k) for k in json.loads(args.draw_keys.read_text())]
    if keys is not None:
        if len(keys) != len(documents) or any(not 0 <= k < (1 << 64) for k in keys):
            parser.error('give one unsigned 64-bit key per roster occurrence')
        corruption.source_key = lambda doc, step, occurrence, seed: keys[occurrence]
    packing = PackingLimits(**snapshot['packing'])
    torch.manual_seed(seed)
    model = RelationExtractor(config).to(device)
    if not args.time:
        model.load_checkpoint_weights(snapshot['model'])
    model.train()
    trainer = update.Trainer(model, tokenizer, options, packing, snapshot['total_steps'], args.step, seed, negatives)
    if args.time:
        trainer.restore(snapshot)
        trainer.step = args.step
        del snapshot
        out = trainer.update(documents)
        emit('timing', seconds=out['seconds'], peak_memory_bytes=out['peak_memory_bytes'],
             peak_reserved_bytes=out['peak_reserved_bytes'], oom_retries=out['oom_retries'],
             drops=len(documents) - out['documents'], objective=out['objective'],
             rollout_row_calls=sum(sum(m['rollout_calls']) for m in out['microbatches']),
             profile_seconds=out['profile_seconds'])
        return
    torch.set_rng_state(snapshot['torch_rng'])
    if device.type == 'cuda' and snapshot['cuda_rng']:
        torch.cuda.set_rng_state(snapshot['cuda_rng'][0], device)
    del snapshot
    plans = plan_training_batch(documents, packing, options['max_slots'])
    emit('input', rows=[(d.record['id'], d.token_count) for d in documents], step=args.step, seed=seed,
         keys=None if keys is None else [str(k) for k in keys], max_calls=options['max_calls'], all_own=args.all_own)
    Trace().install(device)
    started = time.perf_counter()
    _, flows, norm, unclipped, supervised = trainer._accumulate(documents, plans, update.Timings(device, False), {})
    for name, parameter in model.named_parameters():
        emit('update', quantity=f'gradient.{name}', value=parameter.grad)
    emit('update', quantity='grad norms', clipped=norm, unclipped=unclipped, supervised=supervised)
    emit('update', quantity='flows', value=flows)
    emit('completed', seconds=time.perf_counter() - started)


if __name__ == '__main__':
    main()
