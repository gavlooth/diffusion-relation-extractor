"""One optimiser update of one logical batch, and the PyTorch training snapshot.

Ports the update of `rust/src/train/production_loop.rs`: the relation definitions encoded once per
update, the microbatches of `plan_training_batch` with gradient accumulation, the definitions'
backward once on the summed leaf gradient (`UpdateRelations`), the global clip of the network
groups, the scheduled AdamW step and the circuit's Eq. (9) accumulation.

Not ported, as the port plan states: the recovery after a failed allocation and the retry of a
non-finite gradient. A non-finite loss or gradient raises and nothing is stepped.
"""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
import time

import torch

from dre.data.packing import plan_training_batch
from dre.head.relation import definition_batch
from dre.layout import BatchLayout
from dre.train.objective import batch_objective
from dre.train.optimizer import (CircuitOptimizer, Schedule, clip_gradients, neural_optimizer, schedule_end,
                                 set_learning_rates)


class Timings:
    """Seconds per named part; the device is synchronised at both ends of a part when `enabled`."""

    def __init__(self, device, enabled=True):
        self.device, self.enabled, self.seconds = device, enabled, {}

    @contextmanager
    def __call__(self, name):
        if not self.enabled:
            yield
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start


def relation_chunks(model, tokenizer, token_budget):
    """The relation definitions in encoder calls of at most `token_budget` padded tokens.

    A definition never crosses a row and rows are encoded independently, so the split changes no
    value; it keeps one call's graph within the microbatch token budget.
    """
    definitions = model.config["ontology"]["relations"]
    width = min(model.encoder.max_tokens, 512)  # the row width `RelationExtractor.encode_relations` uses
    inputs, positions, owners, layout = definition_batch(definitions, tokenizer, width, model.device)
    rows = max(1, token_budget // width)
    chunks = []
    for first in range(0, inputs.shape[0], rows):
        end = min(first + rows, inputs.shape[0])
        selected = (positions >= first * width) & (positions < end * width)
        start, stop = int(owners[selected].min()), int(owners[selected].max()) + 1
        chunks.append((inputs[first:end], positions[selected] - first * width, owners[selected] - start,
                       BatchLayout.packed(layout.documents_per_row[first:end], width, model.device), start, stop))
    return chunks


def encode_relation_chunk(model, chunk):
    inputs, positions, owners, layout, start, stop = chunk
    with torch.no_grad() if model.config["train"]["freeze_encoder"] else nullcontext():
        states = model.encoder_bank_projection(model.encoder(inputs, layout)).h_final
    token_states = states.reshape(-1, states.shape[-1]).index_select(0, positions)
    return model.relation_definitions(token_states, owners, stop - start)


class Trainer:
    """The model with its two optimisers and the step they are at."""

    def __init__(self, model, tokenizer, options, limits, total_steps, step, seed, negatives=None, profile=True):
        self.model, self.tokenizer, self.options, self.limits = model, tokenizer, options, limits
        self.step, self.seed, self.negatives, self.profile = step, seed, negatives, profile
        self.total_steps = total_steps
        train = model.config["train"]
        self.schedule = Schedule(train["optimizer"], schedule_end(train["optimizer"], total_steps, options), train["phase"])
        self.neural = neural_optimizer(model, self.schedule)
        self.circuit = CircuitOptimizer(model.chain_circuit, self.schedule)
        self.relation_chunks = relation_chunks(model, tokenizer, options["max_padded_tokens"])

    def update(self, documents):
        """One update on the logical batch `documents`; returns its losses, seconds and peak memory."""
        if not documents:
            raise ValueError("an update needs a nonempty logical batch")
        model, device = self.model, self.model.device
        model.train()
        timer = Timings(device, self.profile)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        self.neural.zero_grad(set_to_none=True)
        # Every microbatch reads one leaf of the plain definitions' forward; the tracked forward is
        # recomputed once on the summed leaf gradient (Σ_m Jᵀg_m = Jᵀ Σ_m g_m).
        with timer("relation_definitions_forward"), torch.no_grad():
            relations = torch.cat([encode_relation_chunk(model, chunk) for chunk in self.relation_chunks])
        relations.requires_grad_()
        plans = plan_training_batch(documents, self.limits, self.options["max_slots"])
        microbatches, flows, objective_sum = [], None, 0.0
        for index, physical in enumerate(plans):
            before = time.perf_counter()
            objective = batch_objective(model, documents, physical, relations, self.options, step=self.step,
                                        seed=self.seed, pad_id=self.tokenizer.pad_id, negatives=self.negatives,
                                        profile=timer)
            with timer("backward"):
                objective.loss.backward()
            with timer("circuit_reach"):
                update = objective.flows()
            if update is not None:
                if flows is None:
                    flows = update
                else:
                    flows.add(update)
            metrics = objective.metrics
            metrics.update(microbatch=index, rows=sum(bool(row) for row in physical.placement), row_tokens=physical.tokens,
                           objective=float(objective.terms.per_document.sum().detach()) / len(documents),
                           seconds=time.perf_counter() - before)
            objective_sum += metrics["objective"]
            microbatches.append(metrics)
            del objective, update
        with timer("relation_definitions_backward"):
            for chunk in self.relation_chunks:
                found = encode_relation_chunk(model, chunk)
                if relations.grad is not None and found.requires_grad:
                    found.backward(relations.grad[chunk[-2]:chunk[-1]])
        with timer("clip_and_step"):
            norm, unclipped_norm = clip_gradients(self.neural, self.schedule.settings["gradient_clip_norm"])
            set_learning_rates(self.neural, self.schedule, self.step)
            self.neural.step()
            model.same_entity_linker.project_exponents()
            circuit = None if flows is None else self.circuit.accumulate(flows, self.step)
        self.neural.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak, reserved = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
        else:
            peak = reserved = None
        result = {
            "step": self.step, "documents": len(documents), "tokens": sum(document.token_count for document in documents),
            "slots": sum(sum(batch["slots"]) for batch in microbatches), "objective": objective_sum,
            "microbatches": microbatches, "seconds": time.perf_counter() - started,
            "peak_memory_bytes": peak, "peak_reserved_bytes": reserved, "profile_seconds": dict(timer.seconds),
            "gradient_norm": norm, "unclipped_gradient_norm": unclipped_norm,
            "clip_scale": min(1.0, self.schedule.settings["gradient_clip_norm"] / norm) if norm > 0 else 1.0,
            "learning_rates": {group["kind"]: group["lr"] for group in self.neural.param_groups},
            "circuit_step": self.schedule.circuit_step(self.step), "circuit_accumulation": circuit,
            "circuit_steps": self.circuit.steps,
        }
        self.step += 1
        return result

    def snapshot(self, loader_state: dict) -> dict:
        """Everything a resumed run needs, for `torch.save`.

        Model weights, the AdamW state of every group (moments and step counts), the circuit
        optimiser's momentum, step count and pending flows, the loader state after the last drawn
        batch, the next step, the options and the random generator states. Rust optimiser files are
        not read: a run started from Rust weights begins with fresh moments.
        """
        device = self.model.device
        return {"version": 1, "config": self.model.config, "options": self.options, "model": self.model.state_dict(),
                "neural_optimizer": self.neural.state_dict(), "circuit_optimizer": self.circuit.state_dict(),
                "loader": loader_state, "next_step": self.step, "seed": self.seed, "schedule_end": self.schedule.end,
                "total_steps": self.total_steps, "packing": asdict(self.limits),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}

    def restore(self, snapshot: dict) -> dict:
        """Load a `snapshot()` value (read with `torch.load(..., weights_only=False)` from a trusted
        file) and return its loader state."""
        if snapshot["version"] != 1 or snapshot["config"] != self.model.config or snapshot["options"] != self.options:
            raise ValueError("the training snapshot was written under another configuration")
        if snapshot["schedule_end"] != self.schedule.end or snapshot["seed"] != self.seed:
            raise ValueError("the training snapshot was written under another schedule or seed")
        self.model.load_state_dict(snapshot["model"])
        self.neural.load_state_dict(snapshot["neural_optimizer"])
        # A checkpoint can be read on the CPU without duplicating all model weights on the GPU.
        # Unlike AdamW, the circuit optimiser does not move its tensors when loading a state.
        circuit = snapshot["circuit_optimizer"].copy()
        move = lambda values: tuple(value.to(self.model.device) for value in values)
        if (pending := circuit["pending"]) is not None:
            circuit["pending"] = replace(pending, positive=move(pending.positive), negative=move(pending.negative),
                                         reach=move(pending.reach))
        if circuit["momentum"] is not None:
            circuit["momentum"] = {name: move(values) for name, values in circuit["momentum"].items()}
        self.circuit.load_state_dict(circuit)
        self.step = snapshot["next_step"]
        torch.set_rng_state(snapshot["torch_rng"])
        if self.model.device.type == "cuda" and snapshot["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(snapshot["cuda_rng"])
        return snapshot["loader"]
