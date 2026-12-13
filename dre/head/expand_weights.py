"""Expand legacy decision tensors while preserving their original outputs.

A widened layer keeps its saved columns and starts every new input column at zero, so the saved
columns keep their meaning and the new ones contribute nothing until training moves them.
"""

import math

import torch

from dre.head.keep import KEEP_SCALARS
from dre.head.memory import MEMORY_KINDS, MEMORY_SCALARS
from dre.head.revision import REVISION_KINDS


def _saved(tensors, name, shape):
    value = tensors.get(name)
    if value is None or value.shape != shape:
        raise ValueError(f"checkpoint tensor has a different shape or is missing: {name}")
    return value.detach().cpu()


def _expanded_linear(tensors, expected, prefix, in_width, out_width, columns):
    weight_name, bias_name = prefix + ".weight", prefix + ".bias"
    weight = _saved(tensors, weight_name, (out_width, in_width))
    bias = _saved(tensors, bias_name, (out_width,))
    rows, width = expected[weight_name].shape
    if rows < out_width or width < in_width or expected[bias_name].shape != (rows,):
        raise ValueError(f"cannot expand checkpoint linear layer: {prefix}")
    expanded = weight.new_zeros(rows, width)
    expanded[:out_width, columns] = weight
    result = {weight_name: expanded}
    if rows > out_width:
        bias_expanded = bias.new_empty(rows)
        limit = 1 / math.sqrt(width)
        expanded[out_width:].uniform_(-limit, limit)
        bias_expanded[:out_width] = bias
        bias_expanded[out_width:].uniform_(-limit, limit)
        result[bias_name] = bias_expanded
    return result


def _expand_count(tensors, expected):
    prefix = "count.document_memory."
    recurrent = prefix + "recurrent.weight_ih"
    if recurrent not in tensors or tensors[recurrent].shape == expected[recurrent].shape:
        return {}
    scalar_width = len(MEMORY_SCALARS)
    lift_specs = [(prefix + f"scalar_lifts.{i}", len(kind)) for i, kind in enumerate(MEMORY_KINDS)]
    lift_widths = [expected[name + ".weight"].shape[0] for name, _ in lift_specs]
    packed_rows, current_width = expected[recurrent].shape
    pool_width = current_width - sum(lift_widths) - scalar_width
    memory_width = expected[prefix + "initial_state"].numel()
    old_current_width = pool_width + len(lift_specs) * scalar_width
    old_read_width = memory_width + old_current_width
    read_width = memory_width + current_width

    expanded = {}
    # Keep both pools in place, skip the raw scalars, and keep each lift's saved prefix.
    columns = list(range(pool_width))
    offset = pool_width + scalar_width
    for (name, input_width), width in zip(lift_specs, lift_widths, strict=True):
        if width < scalar_width:
            raise ValueError(f"cannot preserve all saved scalar channels: {name}")
        if width != scalar_width:
            expanded.update(_expanded_linear(tensors, expected, name, input_width, scalar_width, slice(None)))
        columns.extend(range(offset, offset + scalar_width))
        offset += width

    old_recurrent = _saved(tensors, recurrent, (packed_rows, old_current_width))
    weights = old_recurrent.new_zeros(packed_rows, current_width)
    weights[:, columns] = old_recurrent
    expanded[recurrent] = weights

    read_columns = list(range(memory_width)) + [memory_width + col for col in columns]
    output = "count.count_readout_output"
    latent = expected[output + ".bias"].numel()
    for layer, expected_shape in (("first", (read_width, read_width)), ("second", (read_width, read_width)),
                                  ("output", (latent, read_width))):
        name = "count.count_readout_" + layer + ".weight"
        if expected[name].shape != expected_shape:
            raise ValueError(f"inconsistent count readout shape: {name}")
    for layer, destination in (("first", read_columns), ("second", slice(0, old_read_width))):
        expanded.update(_expanded_linear(tensors, expected, "count.count_readout_" + layer,
                                         old_read_width, old_read_width, destination))
    expanded.update(_expanded_linear(tensors, expected, output, old_read_width, latent, slice(0, old_read_width)))
    return expanded


def expand_weights(tensors, expected):
    """Return only tensors added or resized by legacy count, revision and keep migration.

    The caller sets the CPU generator seed before requesting any fresh rows.
    """
    expanded = _expand_count(tensors, expected)
    first = "revision.first.weight"
    if first in tensors and tensors[first].shape != expected[first].shape:
        rows, width = expected[first].shape
        hidden = expected["revision.content.0.weight"].shape[0]
        content_count = sum(name.startswith("revision.content.") and name.endswith(".weight") for name in expected)
        old_lift = max(size for _, size in REVISION_KINDS)
        previous = _saved(tensors, first, (rows, rows))
        weights = previous.new_zeros(rows, width)
        projected_width = content_count * hidden
        weights[:, :projected_width] = previous[:, :hidden].repeat(1, content_count)
        source = rows - len(REVISION_KINDS) * old_lift
        dest = projected_width + source - hidden
        weights[:, projected_width:dest] = previous[:, hidden:source]
        for i, (_, size) in enumerate(REVISION_KINDS):
            prefix = f"revision.widen.{i}."
            lift = expected[prefix + "0.bias"].numel()
            if lift != old_lift:
                expanded.update(_expanded_linear(tensors, expected, prefix + "0", size, old_lift, slice(None)))
                expanded.update(_expanded_linear(tensors, expected, prefix + "2", old_lift, old_lift, slice(0, old_lift)))
            weights[:, dest:dest + old_lift] = previous[:, source:source + old_lift]
            source += old_lift
            dest += lift
        expanded[first] = weights
    digest = "keep.digest_first.weight"
    rows, width = expected[digest].shape
    saved = _saved(tensors, digest, (rows, width - KEEP_SCALARS))
    expanded[digest] = torch.nn.functional.pad(saved, (0, KEEP_SCALARS))
    query = "keep.other_slots_query.weight"
    if query not in tensors:
        expanded[query] = torch.zeros_like(expected[query], device="cpu")
    return expanded


def keep_document_memory_columns(saved, shape, memory_width):
    """A decision readout's input matrix with only its document-memory columns (first) carried."""
    if saved.shape[0] != shape[0] or saved.shape[1] < memory_width or shape[1] < memory_width:
        raise ValueError("cannot carry the document-memory columns of a decision readout")
    weights = saved.new_zeros(shape)
    weights[:, :memory_width] = saved[:, :memory_width]
    return weights


#: The scalar lifts of the clock, the stop readout and the revision network. A checkpoint whose lift
#: layers differ from the current ones in names or shapes gets fresh lifts.
DECISION_LIFTS = ("level_clock.readout.scalar_groups.", "actions.readout.scalar_groups.",
                  "actions.readout.next_level_lift.", "revision.widen.")


def _layer_shapes(tensors, prefix):
    return {name: tuple(value.shape) for name, value in tensors.items() if name.startswith(prefix)}


def upgrade_decision_inputs(prepared, expected, memory_width, fresh_tensors):
    """Move a checkpoint to the current decision readouts in place; return the tensors it replaced
    or added.

    The previous layouts fed raw blocks of very different scales through one-layer lifts of up to
    128 channels per scalar group, read the whole current read of the document memory (its own
    scalar lifts included), started the new input columns of the clock's first layer and the stop
    GRU at random values, and repeated the revision readout's raw content blocks. Lift layers whose
    names or shapes differ start fresh from `fresh_tensors()`. The clock's first layer and the stop
    GRU's input matrix keep their document-memory columns and start every other column at zero; the
    stop GRU's slot query gains zero columns for the clock's read; the revision readout keeps its
    content projections, memories and raw scalars and starts the columns of its lifts at zero.
    """
    fresh = {}
    changed = [prefix for prefix in DECISION_LIFTS
               if _layer_shapes(prepared, prefix) != _layer_shapes(expected, prefix)]
    if changed:
        initial = fresh_tensors()
        for prefix in changed:
            for name in [name for name in prepared if name.startswith(prefix)]:
                del prepared[name]
            fresh.update({name: initial[name] for name in expected if name.startswith(prefix)})
    query = "actions.readout.slot_query.weight"
    if query in prepared and prepared[query].shape != expected[query].shape:
        rows, width = prepared[query].shape
        if width != memory_width or expected[query].shape != (rows, 2 * memory_width):
            raise ValueError(f"cannot widen the stop readout's slot query: {query}")
        fresh[query] = torch.cat((prepared[query], prepared[query].new_zeros(rows, memory_width)), -1)
    for name in ("level_clock.readout.first.weight", "actions.readout.recurrent.weight_ih"):
        if name in prepared and prepared[name].shape != expected[name].shape:
            fresh[name] = keep_document_memory_columns(prepared[name], expected[name].shape, memory_width)
    first = "revision.first.weight"
    if first in prepared and prepared[first].shape != expected[first].shape:
        rows, width = expected[first].shape
        saved = prepared[first]
        content_count = sum(name.startswith("revision.content.") and name.endswith(".weight") for name in expected)
        hidden = expected["revision.content.0.weight"].shape[0]
        memories = sum(expected[f"revision.norms.{i}.gamma"].numel() for i in (content_count, content_count + 1))
        lifts = sum(expected[name].numel() for name in expected
                    if name.startswith("revision.widen.") and name.endswith(".2.bias"))
        carried = content_count * hidden + memories
        scalars = width - carried - lifts
        if saved.shape[0] != rows or saved.shape[1] < carried + scalars:
            raise ValueError(f"cannot carry the revision readout's columns: {first}")
        weights = saved.new_zeros(rows, width)
        weights[:, :carried] = saved[:, :carried]
        weights[:, width - scalars:] = saved[:, saved.shape[1] - scalars:]
        fresh[first] = weights
    prepared.update(fresh)
    return fresh
