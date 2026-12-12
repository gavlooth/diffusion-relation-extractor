"""Replay paired detached circuit sweeps with the live call's transition tables."""

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from threading import Lock

import torch

from dre.circuit.log_space import split_slot_shift
from dre.circuit.transfer import GATED_ELEMENTS, _subtract_normaliser, _transition_product, backward_slot, forward_slot


# The eight-slot graph had comparable latency to 32 slots on the GB10 and
# took less private memory. A partial chunk uses identity padding.
_CHUNK_SLOTS = 8
_CACHE_BYTES = GATED_ELEMENTS * torch.float32.itemsize
_cache = OrderedDict()
_lock = Lock()


@dataclass
class SweepMessages:
    entry: torch.Tensor       # [Q - 1, D, S]
    out: torch.Tensor         # [Q - 1, D, S]
    forward_scale: torch.Tensor  # [Q - 1, 2, D], transition then emission
    after: torch.Tensor       # [Q - 1, D, S]
    backward_scale: torch.Tensor  # [Q - 1, D], increasing slot order
    preceding: torch.Tensor  # [D, S], outside message for slot zero


def _table_tensors(table):
    return table.values, table.top, table.mass


def _static_table(table):
    static = copy(table)
    static.values, static.top, static.mass = (value.clone() for value in _table_tensors(table))
    return static


class _SweepGraph:
    def __init__(self, x, beta, gates, norms, emissions, pads, transfer, stream):
        self.groups = transfer.groups
        self.forward_table = _static_table(transfer._table(0, False))
        self.backward_table = _static_table(transfer._table(0, True))
        self.x, self.beta = x.clone(), beta.clone()
        self.inputs = tuple(value[:_CHUNK_SLOTS].clone(memory_format=torch.contiguous_format)
                            for value in (gates, norms, emissions, pads))
        self.mirrored = tuple(value.clone() for value in self.inputs)
        static = (*_table_tensors(self.forward_table), *_table_tensors(self.backward_table),
                  self.x, self.beta, *self.inputs, *self.mirrored)
        self.storage_bytes = sum(value.nbytes for value in static)
        self.capture_stream = torch.cuda.Stream(device=x.device)
        self.capture_stream.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self.capture_stream):
            # Initialize the matmul workspaces and compile kernels on their capture stream.
            self._chunk()
            self.capture_stream.synchronize()
            before = torch.cuda.memory_reserved(x.device)
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                self.outputs = self._chunk()
            finally:
                self.graph.capture_end()
            self.storage_bytes += max(0, torch.cuda.memory_reserved(x.device) - before)
        self.finished = torch.cuda.Event()
        self.finished.record(self.capture_stream)

    def _forward(self, x, gate, norm):
        x = _subtract_normaliser(x, norm)
        return _transition_product(x, gate, self.forward_table, self.groups, False)

    def _backward(self, beta, gate, norm):
        moved = _transition_product(beta, gate, self.backward_table, self.groups, True)
        return _subtract_normaliser(moved, norm)

    def _chunk(self):
        x, beta = self.x, self.beta
        entries, outputs, forward_scales, outside, backward_scales = [], [], [], [], []
        for gate, norm, emission, pad in zip(*self.inputs, strict=True):
            entry, x, before, after = forward_slot(self._forward, x, gate, norm, emission, pad)
            entries.append(entry)
            outputs.append(x)
            forward_scales.extend((before, after))
        for gate, norm, emission, pad in reversed(tuple(zip(*self.mirrored, strict=True))):
            outside.append(beta)
            beta, scale = backward_slot(self._backward, beta, gate, norm, emission, pad)
            backward_scales.append(scale)
        return SweepMessages(torch.stack(entries), torch.stack(outputs),
                             torch.stack(forward_scales).unflatten(0, (-1, 2)),
                             torch.stack(outside[::-1]), torch.stack(backward_scales[::-1]), beta)

    @staticmethod
    def _upload(destination, sources, start, stop):
        extent = stop - start
        # The forward block is visited from its start; the backward block from its end.
        # The same tail identity padding leaves either direction's carry intact.
        for static, source in zip(destination, sources, strict=True):
            static[:extent].copy_(source[start:stop])
        if extent != _CHUNK_SLOTS:
            destination[-1][extent:].fill_(True)

    def run(self, x, beta, gates, norms, emissions, pads, transfer, stream):
        # The cache can outlive a call and its optimizer step. Upload both original
        # matrix layouts, including the shifted masses of the current transition.
        stream.wait_event(self.finished)
        try:
            for backward, target in ((False, self.forward_table), (True, self.backward_table)):
                for static, current in zip(_table_tensors(target), _table_tensors(transfer._table(0, backward)),
                                           strict=True):
                    static.copy_(current)
            self.x.copy_(x)
            self.beta.copy_(beta)
            slots, rows, states = emissions.shape
            entry, out, after = (x.new_empty(slots, rows, states) for _ in range(3))
            forward_scale = x.new_empty(slots, 2, rows)
            backward_scale = x.new_empty(slots, rows)
            tensors = gates, norms, emissions, pads
            for start in range(0, slots, _CHUNK_SLOTS):
                stop = min(start + _CHUNK_SLOTS, slots)
                other_start, other_stop = slots - stop, slots - start
                self._upload(self.inputs, tensors, start, stop)
                self._upload(self.mirrored, tensors, other_start, other_stop)
                self.graph.replay()
                extent = stop - start
                block = self.outputs
                entry[start:stop].copy_(block.entry[:extent])
                out[start:stop].copy_(block.out[:extent])
                forward_scale[start:stop].copy_(block.forward_scale[:extent])
                after[other_start:other_stop].copy_(block.after[:extent])
                backward_scale[other_start:other_stop].copy_(block.backward_scale[:extent])
                self.x.copy_(block.out[extent - 1])
                self.beta.copy_(block.preceding)
            return SweepMessages(entry, out, forward_scale, after, backward_scale, self.beta.clone())
        finally:
            self.finished.record(stream)


def _estimated_bytes(x, groups):
    rows, states = x.shape
    # Both directions own transition tables and per-slot inputs and outputs.
    # The serial graph reuses partial product and gate-reduction scratch.
    table = 4 * states**2 + 2 * states
    slot = rows * (2 * groups**2 + 8 * states + 5)
    work = rows * (3 * groups * states + 4 * states)
    return (table + _CHUNK_SLOTS * slot + work) * x.element_size()


def _cache_room(needed):
    while sum(graph.storage_bytes for graph in _cache.values()) + needed > _CACHE_BYTES:
        # Keep small row counts resident instead of replacing several with one large graph.
        retired = max((key for key, graph in _cache.items()
                       if graph.storage_bytes >= needed and graph.finished.query()),
                      key=lambda key: _cache[key].storage_bytes, default=None)
        if retired is None:
            return False
        del _cache[retired]
    return True


def _gpu_room(device, needed):
    properties = torch.cuda.get_device_properties(device)
    limit = properties.total_memory * torch.cuda.get_per_process_memory_fraction(device)
    return needed <= limit - torch.cuda.memory_reserved(device) and needed <= torch.cuda.mem_get_info(device)[0]


def detached_sweeps(transfer, x, beta, gated, emission, padded):
    """Reuse a CUDA graph for the exact order of both slot recursions when its workspace fits."""
    if (torch.is_grad_enabled() or not x.is_cuda or x.dtype not in (torch.float32, torch.float64)
            or x.dtype != beta.dtype or x.dtype != emission.dtype or x.dtype != transfer.weights.dtype
            or x.dtype != gated.log.dtype or x.dtype != gated.norm.dtype
            or not x.numel() or emission.shape[1] - 1 < _CHUNK_SLOTS
            or x.numel() * transfer.groups > GATED_ELEMENTS or torch.is_autocast_enabled("cuda")):
        return None
    device = x.device
    key = (device, x.shape, x.dtype, transfer.groups, torch.get_float32_matmul_precision(),
           torch.are_deterministic_algorithms_enabled())
    with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad(), _lock:
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream(device)
        graph = _cache.get(key)
        if graph is None:
            needed = _estimated_bytes(x, transfer.groups)
            if not _cache_room(needed) or not _gpu_room(device, needed):
                return None
        first, first_scale = split_slot_shift(x, padded[:, 0], emission=emission[:, 0], previous=x)
        gates = gated.log[:, 1:, 0].transpose(0, 1)
        norms = gated.norm[:, 1:, 0].transpose(0, 1)
        emissions = emission[:, 1:].transpose(0, 1)
        pads = padded[:, 1:].transpose(0, 1)
        if graph is None:
            graph = _SweepGraph(first, beta, gates, norms, emissions, pads, transfer, stream)
            if not _cache_room(graph.storage_bytes):
                return None
            _cache[key] = graph
        else:
            _cache.move_to_end(key)
        return graph.run(first, beta, gates, norms, emissions, pads, transfer, stream), first, first_scale
