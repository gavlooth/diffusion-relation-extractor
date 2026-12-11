"""The trained source-prefix forward process (H125), not independent slot deletion.

Task adaptations to S1: facts have five fields, aliases are source boundaries, and
whole facts have creation lifetimes. Discrete draws produce the same revisable
FieldState used by extraction; their clean identities are supervision only.
"""

from dataclasses import dataclass
import hashlib
import math

from dre.data.loader import mix64

_MASK = (1 << 64) - 1


def indexed_uniform(seed, document_key, step=0, slot=0, sample=0, channel=0):
    key = mix64(seed ^ 0x747269706C657431)
    for value in (document_key, step, slot, sample, channel):
        key = mix64(((key + 0x9E3779B97F4A7C15) & _MASK) ^ mix64(value))
    return (key >> 40) / 16777216


def source_key(document, step, occurrence, seed):
    digest = hashlib.sha256()
    record = document.record
    for value in (record['source'], record['source'], record['id'], record['text']):
        data = value.encode('utf-8')
        digest.update(len(data).to_bytes(8, 'little'))
        digest.update(data)
    for value in (step, occurrence, seed):
        digest.update(value.to_bytes(8, 'little'))
    return int.from_bytes(digest.digest()[:8], 'little')


@dataclass(frozen=True)
class Survivor:
    fact: int
    alias: int
    revealed: tuple[bool, ...]


@dataclass(frozen=True)
class CorruptionDraw:
    key: int
    level: float | None
    soft: bool
    own: bool
    lifetimes: tuple[float, ...]
    survivors: tuple[Survivor, ...]
    overflow: bool


def forward_survivors(alias_counts, lifetimes, level, seed, key):
    """Keep the original keyed levels but assign each role's larger level to its start (H135)."""
    result = []
    for fact, lifetime in enumerate(lifetimes):
        if lifetime < level:
            break
        alias = int(indexed_uniform(seed, key, slot=fact, channel=43) * alias_counts[fact])
        relation, ss, se, os, oe = (indexed_uniform(seed, key, slot=fact, sample=f, channel=44)
                                    for f in range(5))
        threshold = level / lifetime
        reveal = (relation >= threshold, max(ss, se) >= threshold, min(ss, se) >= threshold,
                  max(os, oe) >= threshold, min(os, oe) >= threshold)
        result.append(Survivor(fact, alias, reveal))
    return result


def draw_corruption(document, alias_counts, *, seed, step, occurrence, max_slots,
                    soft_probability, own_probability):
    key = source_key(document, step, occurrence, seed)
    soft = indexed_uniform(seed, key, channel=41) < soft_probability
    own = indexed_uniform(seed, key, channel=45) < own_probability
    level = None if own else indexed_uniform(seed, key, channel=40) + .5 / 16777216
    lifetimes = tuple(sorted((indexed_uniform(seed, key, slot=f, channel=42)
                              for f in range(len(alias_counts))), reverse=True))
    survivors = [] if level is None else forward_survivors(alias_counts, lifetimes, level, seed, key)
    return CorruptionDraw(key, level, soft, own, lifetimes, tuple(survivors[:max_slots]), len(survivors) > max_slots)


def forward_extra_weight(level, own=False):
    """S2 Table 5 inverse-mask floor, applied only to hidden survivor fields."""
    if own:
        return 0.
    exposure = -level * math.log(level) if level > 0 else 0.
    return 1 / max(level, exposure, 1e-2) - 1


def own_probability(options, step):
    start = options['exposure_warmup_start_step']
    if start <= step < start + options['exposure_warmup_updates']:
        return 0.
    return options['exposure_own_probability']
