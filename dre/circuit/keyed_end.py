"""Start-keyed Codpula Eq. (10) end leaves and demanded laws (H135).

A canonical start selects one directed law. Width limits the scored band, not
span support. The untilted byte law appears in both numerator and normaliser;
soft evidence appears only in the numerator, and only at the condition's key.
"""

from bisect import bisect_right
from collections import defaultdict
from functools import cached_property
from itertools import accumulate

import torch
from torch.utils.checkpoint import checkpoint

from dre.circuit.log_space import NEG_INF, finite, log_add, log_product, log_sum, scatter_log_sum, take_rows

PLAIN = ("plain",)


def _points(spec, tokens, classes):
    kind = spec[0]
    if kind == "point":
        return (spec[1],)
    if kind == "set":
        return spec[1]
    if kind in ("values", "tokens", "value"):
        allowed = (spec[1],) if kind == "value" else spec[1]
        return tuple((t, b) for t in allowed if 0 <= t < tokens for b in range(classes))
    return None


class KeyedEnds:
    def __init__(self, call, banks, condition_keys, fixed):
        self.call = call
        self.end_potential = banks[2].potential, banks[4].potential
        self.held = None if banks[2].byte_law.held is None else torch.stack((fixed[2], fixed[4]), -1)
        self.held_keys = condition_keys
        self.normalisers = {}
        self.cover_limits = {}
        self.none = call.canonical_alias[:, -1, 0]
        self.tilt = None
        if call.canonical is not None and call.end_feedback_key is not None and any(
                key >= 0 for doc in condition_keys for keys in doc for key in keys):
            keys = torch.tensor(condition_keys, dtype=torch.long, device=call.device).reshape(call.documents, call.slots, 2)
            self.keys = keys
            self.tilt = (keys >= 0) & (keys == call.end_feedback_key) & ~torch.stack((fixed[2], fixed[4]), -1)

    @cached_property
    def first(self):
        call = self.call
        # The prefix maximum skips tokens without a raw byte; the first strict
        # crossing is also the first covering token when NFC covers overlap.
        rights = call.canonical_alias[:, :-1].amax(-1).cummax(-1).values
        boundaries = torch.arange(call.first_key_count, device=call.device).expand(call.documents, -1)
        return torch.searchsorted(rights.contiguous(), boundaries.contiguous(), right=True)

    @cached_property
    def potential(self):
        call = self.call
        prior = call.end_prior
        potentials = []
        for role, potential in enumerate(self.end_potential):
            unary = prior[:, role, None] if prior is not None else 0.
            if isinstance(unary, torch.Tensor) and self.held is not None:
                unary = torch.where(self.held[..., role, None], unary.detach(), unary)
            value = potential - unary
            potentials.append(value - finite(value.detach().amax(-1, keepdim=True)))
        return torch.stack(potentials, 1)

    @cached_property
    def table(self):
        call = self.call
        rows = max(call.tables[field].shape[0] for field in (2, 4))
        tables = []
        for field in (2, 4):
            table = call.tables[field]
            shifted = table - finite(table.detach().amax(-2, keepdim=True))
            tables.append(shifted.expand(rows, -1, -1))
        return torch.stack(tables, 1)

    def _table_documents(self, d):
        return d if self.table.shape[0] > 1 else torch.zeros_like(d)

    def _index(self, *columns):
        return tuple(torch.as_tensor(col, dtype=torch.long, device=self.call.device) for col in columns)

    def _requests(self, requests):
        return self._index(*zip(*requests, strict=True))

    def _geometry(self, d, key):
        none = key == self.none[d]
        first = self.first[d, key.clamp(0, self.first.shape[-1] - 1)]
        valid = (key >= 0) & (key < self.none[d] - 1)
        return none, first.clamp_max(self.call.end_band.shape[1] - 1), valid

    def _byte_rows(self, d, q, role, t):
        """Base log byte rows for aligned requests and their value/point indices."""
        call = self.call
        query = take_rows(call.byte_query, 1 + 2 * role, d, q)
        held = None if self.held is None else self.held[d, q, role]
        source = call.byte_source
        if t.ndim == 2:
            query = query.unsqueeze(1)
            d = d.unsqueeze(1)
        logits = query + take_rows(source, d, t)
        outside = call.byte_outside[d, t]
        unsupported = outside.all(-1, keepdim=True)
        log = logits.masked_fill(outside, NEG_INF).masked_fill(unsupported, 0.).log_softmax(-1)
        log = log.masked_fill(outside | unsupported, NEG_INF)
        if held is not None:
            while held.ndim < log.ndim:
                held = held.unsqueeze(-1)
            log = torch.where(held, log.detach(), log)
        return log

    def _score(self, d, q, role, first, last):
        call = self.call
        width = call.end_band.shape[-1]
        distance = last - first
        band = take_rows(call.end_band, d, first, distance.clamp(0, width - 1))
        if call.end_strength is not None:
            band = band * take_rows(call.end_strength, role)
        tail = take_rows(call.end_tail, role) if call.end_tail is not None else 0.
        score = torch.where(distance < width, band, tail).masked_fill(distance < 0, NEG_INF)
        if self.held is not None:
            score = torch.where(self.held[d, q, role], score.detach(), score)
        return score

    def _weights(self, d, q, role, key):
        """A demand tile's log token/byte weights without its state table."""
        call = self.call
        t = torch.arange(call.classes(2), device=call.device)
        none, first, valid = self._geometry(d, key)
        positive = self._score(d[:, None], q[:, None], role[:, None], first[:, None], t)
        zero = self._score(d[:, None], q[:, None], role[:, None], first[:, None], t - 1)
        score = torch.cat((zero.unsqueeze(-1), positive.unsqueeze(-1).expand(-1, -1, call.byte_source.shape[-1] - 1)), -1)
        alias = call.canonical_alias[d]
        legal = valid[:, None, None] & (alias > key[:, None, None]) & (alias < self.none[d, None, None])
        law = self._byte_rows(d, q, role, t.expand(len(d), -1))
        base = take_rows(self.potential, d, role, q).unsqueeze(-1) + law + score
        base = base.masked_fill(~legal, NEG_INF)
        # NONE is a different positive endpoint, not a byte position or EMPTY.
        return torch.where(none[:, None, None] & (alias == self.none[d, None, None]), 0., base)

    def _tilted(self, base, d, q, role, key, alias):
        if self.tilt is None:
            return base
        active = self.tilt[d, q, role] & (key == self.keys[d, q, role])
        if base.ndim == 3:
            active = active[:, None, None]
            d, q, role = (x[:, None, None] for x in (d, q, role))
        tilt = take_rows(self.call.canonical, 1 + 2 * role, d, q, alias.clamp_min(0))
        base = base + tilt.masked_fill(~active | (alias < 0) | base.isneginf(), 0.)
        return base

    def _mask(self, weight, specs):
        if isinstance(specs, tuple) and isinstance(specs[0], str):
            specs = [specs] * len(weight)
        allowed, forbidden, restricted = [], [], []
        for row, spec in enumerate(specs):
            if spec[0] == "plain":
                continue
            points = _points(spec, *weight.shape[-2:])
            if points is None:
                if spec[0] != "except_points":
                    raise ValueError(f"unknown keyed end event {spec[0]}")
                forbidden.extend((row, t, b) for t, b in spec[1])
            else:
                restricted.append(row)
                allowed.extend((row, t, b) for t, b in points)
        if not restricted and not forbidden:
            return weight
        legal = torch.ones_like(weight, dtype=torch.bool)
        if restricted:
            legal[restricted] = False
        for entries, value in ((allowed, True), (forbidden, False)):
            entries = [(r, t, b) for r, t, b in entries if 0 <= t < weight.shape[1] and 0 <= b < weight.shape[2]]
            if entries:
                legal[self._requests(entries)] = value
        return weight.masked_fill(~legal, NEG_INF)

    def _product(self, d, role, rows):
        return log_product(rows.unsqueeze(1), take_rows(self.table, self._table_documents(d), role)).squeeze(1)

    def _grouped_product(self, requests, rows, *, transpose=False):
        """One batched product sharing each document/role table across all its slots."""
        groups = {}
        owners, positions = [], []
        for d, _, role, _ in requests:
            if self.table.shape[0] == 1:
                d = 0
            i, count = groups.get((d, role), (len(groups), 0))
            groups[d, role] = i, count + 1
            owners.append(i)
            positions.append(count)
        if len(groups) == 1:
            d, role = next(iter(groups))
            table = self.table[d:d + 1, role]
            return log_product(rows.unsqueeze(0), table.transpose(-1, -2) if transpose else table)[0]
        d, role = self._requests(groups)
        table = self.table[d, role]
        if transpose:
            table = table.transpose(-1, -2)
        if len(groups) == len(requests):
            return log_product(rows.unsqueeze(1), table).squeeze(1)
        i, at = self._index(owners, positions)
        extent = max(positions) + 1
        if len(groups) * extent > len(requests) * table.shape[-1]:
            return log_product(rows.unsqueeze(1), take_rows(table, i)).squeeze(1)
        packed = rows.new_full((len(groups), extent, rows.shape[-1]), NEG_INF)
        return log_product(packed.index_put((i, at), rows), table)[i, at]

    def _norm(self, requests):
        d, q, role, key = self._requests(requests)
        norm = self._grouped_product(requests, log_sum(self._weights(d, q, role, key), -1))
        return torch.where((key == self.none[d]).unsqueeze(-1), 0., norm)

    def _cover_limits(self, document):
        if document not in self.cover_limits:
            alias = self.call.alias_host[document]
            none = alias[-1][0]
            left = [min((v for v in offsets if v >= 0), default=none) for offsets in alias[:-1]]
            first = list(accumulate((max(offsets) for offsets in alias[:-1]), max))
            safe = list(reversed(list(accumulate(reversed(left), min))))
            self.cover_limits[document] = first, safe
        return self.cover_limits[document]

    def _suffix_norm(self, document, slot, kind, keys):
        """One reverse cumulative end-state sum shared by all starts of this slot/role."""
        call = self.call
        tokens, width = call.classes(2) - 1, call.end_band.shape[-1]
        axis = torch.arange(tokens, device=call.device)
        d, q, role = self._index([document], [slot], [kind])
        law = self._byte_rows(d, q, role, torch.arange(tokens + 1, device=call.device)[None])[0]
        table_document = document if self.table.shape[0] > 1 else 0
        base = self.potential[document, kind, slot, :tokens, None] + self.table[table_document, kind, :tokens]
        aliases = call.canonical_alias[document, :tokens]
        positive = law[:tokens, 1:].masked_fill(aliases[:, 1:] < 0, NEG_INF)
        pos = base + log_sum(positive, -1, keepdim=True)
        zero = base + law[:tokens, :1].masked_fill(aliases[:, :1] < 0, NEG_INF)
        zero = torch.cat((zero[1:], zero.new_full((1, call.states), NEG_INF)), 0)
        zero_key = torch.cat((aliases[1:, 0], aliases.new_full((1,), -1)))
        groups = log_add(pos, zero)

        def partial(last, key):
            valid = aliases[last, 1:] > key.unsqueeze(-1)
            pos = take_rows(base, last) + log_sum(take_rows(positive, last).masked_fill(~valid, NEG_INF), -1, keepdim=True)
            return log_add(pos, take_rows(zero, last).masked_fill((zero_key[last] <= key).unsqueeze(-1), NEG_INF))
        # An empty prefix has exactly zero mass and its byte adjoints are zero.
        suffix = groups.masked_fill(groups.isneginf(), NEG_INF).flip(0).logcumsumexp(0).flip(0)
        suffix = torch.cat((suffix, suffix.new_full((1, call.states), NEG_INF)), 0)
        key, = self._index(keys)
        none, first, valid = self._geometry(d.expand_as(key), key)
        first = first.clamp_max(tokens - 1)
        # Adjacent NFC tokens can share a widened raw cover. The suffix starts
        # only where every alias is later than the key; reduce the overlap explicitly.
        first_cover, safe_cover = self._cover_limits(document)
        overlap = [(bisect_right(first_cover, k) + width, bisect_right(safe_cover, k)) for k in keys]
        tail_offset = call.end_tail[kind] if call.end_tail is not None else base.new_zeros(())
        if self.held is not None:
            tail_offset = torch.where(self.held[document, slot, kind], tail_offset.detach(), tail_offset)
        bytes_per_key = 5 * width * (call.states + call.byte_source.shape[-1]) * base.element_size()
        tile = max(1, call.program_workspace() // bytes_per_key)
        norms = []
        for at in range(0, len(key), tile):
            sl = slice(at, at + tile)
            start_at = first[sl]
            last = start_at[:, None] + axis[:width]
            near = partial(last.clamp_max(tokens - 1), key[sl, None])
            band = self._score(d, q, role, start_at[:, None], last)
            near = (near + band.unsqueeze(-1)).masked_fill((last >= tokens).unsqueeze(-1), NEG_INF)
            bounds = overlap[sl]
            suffix_at, = self._index([min(max(low, high), tokens) for low, high in bounds])
            tail = take_rows(suffix, suffix_at)
            extras = [(row, j) for row, (low, high) in enumerate(bounds) for j in range(low, high)]
            extra_tile = max(1, tile * width)
            for extra_at in range(0, len(extras), extra_tile):
                row, j = self._requests(extras[extra_at:extra_at + extra_tile])
                more = partial(j, key[sl][row])
                tail = log_add(tail, scatter_log_sum(more, row, len(start_at)))
            tail = tail + tail_offset
            norm = log_add(log_sum(near, 1), tail).masked_fill(~valid[sl, None], NEG_INF)
            norms.append(torch.where(none[sl, None], 0., norm))
        return norms[0] if len(norms) == 1 else torch.cat(norms)

    def _tile_size(self, count):
        call = self.call
        # Gathered tables and the log-product repair can coexist, along with byte rows.
        row = call.classes(2) * (4 * call.states + 6 * call.byte_source.shape[-1]) * call.gates.element_size()
        return max(1, min(count, call.program_workspace() // row))

    def unit(self, request):
        d, q, role, key, spec = request
        return spec == PLAIN and (self.tilt is None or self.held_keys[d][q][role] != key)

    def prepare(self, requests):
        """Deduplicate normalisers over events/partitions, retaining only `[keys,S]`."""
        groups = defaultdict(list)
        for d, q, role, key in dict.fromkeys(request[:4] for request in requests
                                           if len(request) == 4 or not self.unit(request)):
            if (d, q, role, key) not in self.normalisers:
                groups[d, q, role].append(key)
        if groups:
            # Caching within checkpoint's callable would change the recomputation graph.
            _ = self.potential, self.table, self.first
        direct = []
        width, tokens = self.call.end_band.shape[-1], self.call.classes(2) - 1
        for (d, q, role), keys in groups.items():
            if len(keys) * (tokens - width) > tokens:
                # The smallest suffix is independent of the number of demanded keys.
                normalisers = self._recompute(self._suffix_norm, d, q, role, keys)
                self.normalisers.update(zip(((d, q, role, k) for k in keys), normalisers.unbind(), strict=True))
            else:
                direct.extend((d, q, role, k) for k in keys)
        if direct:
            tile = self._tile_size(len(direct))
            for i in range(0, len(direct), tile):
                at = direct[i:i + tile]
                norms = self._recompute(self._norm, at)
                self.normalisers.update(zip(at, norms.unbind(), strict=True))

    @staticmethod
    def _recompute(fn, *args):
        if not torch.is_grad_enabled():
            return fn(*args)
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)

    def _sparse_point_budget(self):
        call = self.call
        # Each sparse point builds a [states] logit row and a [classes] byte-law row plus indices.
        row = (4 * call.states + 4 * call.byte_source.shape[-1]) * call.gates.element_size() + 32
        return max(1, call.program_workspace() // row)

    def _sparse_chunk(self, d_all, q_all, role_all, key_all, row, t, b, outputs):
        d, q, role, key = d_all[row], q_all[row], role_all[row], key_all[row]
        none, first, valid = self._geometry(d, key)
        alias = self.call.canonical_alias[d, t, b]
        law = self._byte_rows(d, q, role, t).gather(-1, b[:, None]).squeeze(-1)
        base = take_rows(self.potential, d, role, q, t) + self._score(d, q, role, first, t - (b == 0).long()) + law
        base = base.masked_fill(~valid | (alias <= key) | (alias >= self.none[d]), NEG_INF)
        base = self._tilted(base, d, q, role, key, alias)
        logits = base[:, None] + take_rows(self.table, self._table_documents(d), role, t)
        none_mass = self._tilted(torch.zeros_like(base), d, q, role, key, alias)
        logits = torch.where((none & (alias == self.none[d]))[:, None], none_mass[:, None], logits)
        return scatter_log_sum(logits, row, outputs)

    def _sparse(self, requests, inputs):
        call = self.call
        points = [(row, t, b) for row, aliases in enumerate(inputs) for t, b in aliases
                  if 0 <= t < call.classes(2) and 0 <= b < call.byte_source.shape[-1]]
        if not points:
            return call.gates.new_full((len(inputs), call.states), NEG_INF)
        request_tensors = self._requests(requests)
        if torch.is_grad_enabled():
            # Caching within checkpoint's callable would change the recomputation graph.
            _ = self.potential, self.table, self.first
        budget = self._sparse_point_budget()
        total = None
        for start in range(0, len(points), budget):
            chunk = self._requests(points[start:start + budget])
            part = self._recompute(self._sparse_chunk, *request_tensors, *chunk, len(inputs))
            total = part if total is None else log_add(total, part)
        return total

    def _dense_numerators(self, d, q, role, key, specs):
        base = self._weights(d, q, role, key)
        law = self._mask(self._tilted(base, d, q, role, key, self.call.canonical_alias[d]), specs)
        mass = self._product(d, role, log_sum(law, -1))
        none = log_sum(law[:, -1], -1, keepdim=True)
        return torch.where((key == self.none[d]).unsqueeze(-1), none, mass)

    def leaves(self, requests):
        """`(document, slot, role, canonical start key, end spec)` -> exact event log masses."""
        if not requests:
            return self.call.gates.new_empty((0, self.call.states))
        unique = list(dict.fromkeys(requests))
        dense, sparse = [], []
        for i, request in enumerate(unique):
            spec = request[-1]
            if self.unit(request):
                continue
            if (points := _points(spec, self.call.classes(2), self.call.byte_source.shape[-1])) is not None:
                sparse.append((i, points))
            else:
                dense.append(i)
        self.prepare([unique[i] for i in dense] + [unique[i] for i, _ in sparse])
        values = self.call.gates.new_zeros((len(unique), self.call.states))
        if sparse:
            at, points = zip(*sparse, strict=True)
            keys = [unique[i][:4] for i in at]
            mass = self._sparse(keys, points) - finite(torch.stack([self.normalisers[k] for k in keys]))
            values = values.index_copy(0, self._index(at)[0], mass)
        if dense:
            tile = self._tile_size(len(dense))
            for j in range(0, len(dense), tile):
                at = dense[j:j + tile]
                keys = [unique[i][:4] for i in at]
                specs = [unique[i][-1] for i in at]
                args = self._requests(keys)
                raw = self._recompute(self._dense_numerators, *args, specs)
                norm = torch.stack([self.normalisers[k] for k in keys])
                mass = raw - finite(norm)
                if self.tilt is not None and PLAIN in specs:
                    d, q, role, key = args
                    unit = self._index([spec == PLAIN for spec in specs])[0].bool()
                    neutral = ~(self.tilt[d, q, role] & (key == self.keys[d, q, role]))
                    mass = torch.where((unit & neutral).unsqueeze(-1),
                                       torch.where(torch.isfinite(norm), 0., NEG_INF), mass)
                values = values.index_copy(0, self._index(at)[0], mass)
        if len(unique) == len(requests):
            return values
        at = {request: i for i, request in enumerate(unique)}
        return take_rows(values, self._index([at[request] for request in requests])[0])

    def aliases(self, requests, outside, *, retain=True):
        """Alias log masses with weighted outside end states, in request order."""
        if not requests:
            return self.call.gates.new_empty((0, self.call.classes(2), self.call.byte_source.shape[-1]))
        keys = [request[:4] for request in requests]
        if not retain:
            transient = set(keys) - self.normalisers.keys()
            self.prepare(keys)
        result = []
        tile = self._tile_size(len(keys))
        for i in range(0, len(keys), tile):
            at = slice(i, i + tile)
            picked = keys[at]
            d, q, role, key = self._requests(picked)
            base = self._weights(d, q, role, key)
            none = (key == self.none[d]).unsqueeze(-1)
            missing = {k: i for i, k in enumerate(picked) if k not in self.normalisers}
            if missing:
                indices, = self._index(list(missing.values()))
                norm = self._grouped_product(missing, log_sum(base[indices], -1)).masked_fill(none[indices], 0.)
                self.normalisers.update(zip(missing, norm.unbind(), strict=True))
            norm = torch.stack([self.normalisers[k] for k in picked])
            row = self._tilted(base, d, q, role, key, self.call.canonical_alias[d])
            row = self._mask(row, [request[-1] for request in requests[at]])
            mix = self._grouped_product(picked, outside[at] - finite(norm), transpose=True)
            mix = torch.where(none, log_sum(outside[at], -1, keepdim=True), mix)
            result.append(row + mix.unsqueeze(-1))
        if not retain:
            for key in transient:
                del self.normalisers[key]
        return result[0] if len(result) == 1 else torch.cat(result)

    def head_point_scores(self, d, q, role, key, row, token, byte):
        """Log scores of points in the direct pointer auxiliary, with no state table."""
        _ = self.potential, self.first
        return self._recompute(self._head_point_scores, d, q, role, key, row, token, byte)

    def _head_point_scores(self, d, q, role, key, row, token, byte):
        weights = self._weights(d, q, role, key)
        return take_rows(weights, row, token, byte) - take_rows(finite(log_sum(weights.flatten(1), -1)), row)

    def draw_rows(self, d, q, subjects, key, spec, state):
        """One sampled state column per start, subjects first and objects after."""
        roles = (torch.arange(len(d), device=d.device) >= subjects).long()
        base = self._weights(d, q, roles, key)
        row = self._tilted(base, d, q, roles, key, self.call.canonical_alias[d])
        # Only the sampled state's column is read; the state normaliser cancels.
        columns = []
        for field, at in ((2, slice(None, subjects)), (4, slice(subjects, None))):
            docs, states = d[at], state[at]
            if not len(docs):
                continue
            table = self.call.tables[field]
            columns.append(take_rows(table.transpose(-1, -2), docs if table.shape[0] > 1 else torch.zeros_like(docs), states))
        column = columns[0] if len(columns) == 1 else torch.cat(columns)
        column = column - finite(column.detach().amax(-1, keepdim=True))
        column = column.masked_fill((key == self.none[d]).unsqueeze(-1), 0.)
        return self._mask(row + column.unsqueeze(-1), spec)
