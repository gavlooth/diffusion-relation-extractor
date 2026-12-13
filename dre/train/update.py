"""One optimiser update of one logical batch, and the PyTorch training snapshot.

Ports the update of `rust/src/train/production_loop.rs`: the relation definitions encoded once per
update, the microbatches of `plan_training_batch` with gradient accumulation, the definitions'
backward once on the summed leaf gradient (`UpdateRelations`), the global clip of the network
groups, the scheduled AdamW step and the circuit's Eq. (9) accumulation.

An allocation failure before either optimiser steps discards the whole attempt and retries the
same document draws in smaller microbatches. A singleton refusal is fatal, as is a shared refusal
when no microbatch can be made smaller. Non-finite losses and gradients are not retried.
"""

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
import gc
import logging
import time

import torch

from dre.data.packing import plan_training_batch
from dre.head.expand_weights import DECISION_LIFTS
from dre.head.relation import definition_batch
from dre.layout import RelationDefinitionChunkLayout
from dre.train.objective import batch_objective, training_call_floor, training_call_limit
from dre.train.optimizer import (CircuitOptimizer, Schedule, adamw_names, clip_gradients, migrate_adamw,
                                 neural_optimizer, schedule_end, set_learning_rates)


def refinement_metrics(batches):
    """Count observed training prefixes separately from paired terminal rewards."""
    calls = [count for batch in batches for own, count in zip(batch["own"], batch["rollout_calls"], strict=True)
             if own]
    decisions = sum(batch["first_stop_decisions"] for batch in batches)
    stops = sum(batch["first_stops"] for batch in batches)
    probes = [batch["action_probe"] for batch in batches if batch["action_probe"] is not None]
    successors = [probe["next_stop"]["advantage"] for probe in probes if probe["next_stop"] is not None]
    changes = [probe["next_stop"]["advantage"] - probe["advantage"]
               for probe in probes if probe["next_stop"] is not None]
    rewards = [probe["advantage"] for probe in probes] + successors
    early = [probe["advantage"] for probe in probes if probe["call"] == 2 and probe["stopped"]]
    return dict(own_documents=len(calls), ordinary_calls=sum(calls),
                mean_ordinary_calls=sum(calls) / len(calls) if calls else None,
                max_ordinary_calls=max(calls, default=None),
                first_stop_decisions=decisions, first_stops=stops,
                first_stop_rate=stops / decisions if decisions else None,
                comparisons=len(rewards), positive=sum(x > 0 for x in rewards),
                next_stop_comparisons=len(successors), next_stop_gains=sum(x > 0 for x in successors),
                next_stop_losses=sum(x < 0 for x in successors),
                diminishing_returns=sum(x < 0 for x in changes),
                mean_change_in_f1_gain=sum(changes) / len(changes) if changes else None,
                negative=sum(x < 0 for x in rewards), tied=rewards.count(0),
                mean_f1_gain=sum(rewards) / len(rewards) if rewards else None,
                first_stops_compared=len(early), first_stops_with_gain=sum(x > 0 for x in early),
                mean_f1_gain_after_first_stop=sum(early) / len(early) if early else None)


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

    A definition never crosses a row and rows are encoded independently. The split keeps one
    call's graph within the microbatch token budget.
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
        chunk_layout = RelationDefinitionChunkLayout.packed(layout.documents_per_row[first:end], width, model.device)
        chunks.append((inputs[first:end], positions[selected] - first * width, owners[selected] - start,
                       chunk_layout, start, stop))
    return chunks


def encode_relation_chunk(model, chunk):
    inputs, positions, owners, layout, start, stop = chunk
    with torch.no_grad() if model.config["train"]["freeze_encoder"] else nullcontext():
        states = model.encoder_bank_projection(model.encoder(inputs, layout)).h_final
    token_states = states.reshape(-1, states.shape[-1]).index_select(0, positions)
    return model.relation_definitions(token_states, owners, stop - start)


def _rng_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None


def _set_rng_state(device, state):
    cpu, cuda = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device)


def split_microbatch(documents, physical, limits, max_slots):
    """Replan the failed placement's document halves, keeping their logical occurrence indices."""
    indices = [index for row in physical.placement for index in row]
    width = (len(indices) + 1) // 2
    plans = []
    for first in range(0, len(indices), width):
        selected = indices[first:first + width]
        for plan in plan_training_batch([documents[index] for index in selected], limits, max_slots):
            plans.append(replace(plan, placement=tuple(tuple(selected[index] for index in row)
                                                       for row in plan.placement)))
    return plans


class Trainer:
    """The model with its two optimisers and the step they are at."""

    def __init__(self, model, tokenizer, options, limits, total_steps, step, seed, negatives=None, profile=True):
        training_calls, floor = training_call_limit(options), training_call_floor(options)
        if type(training_calls) is not int or not 1 <= training_calls <= options["max_calls"]:
            raise ValueError("max_training_calls must be an integer from 1 through max_calls")
        if type(floor) is not int or not 1 <= floor <= training_calls:
            raise ValueError("min_training_calls must be an integer from 1 through the training call limit")
        self.model, self.tokenizer, self.options, self.limits = model, tokenizer, options, limits
        self.step, self.seed, self.negatives, self.profile = step, seed, negatives, profile
        self.total_steps = total_steps
        train = model.config["train"]
        self.schedule = Schedule(train["optimizer"], schedule_end(train["optimizer"], total_steps, options), train["phase"])
        self.neural = neural_optimizer(model, self.schedule)
        self.circuit = CircuitOptimizer(model.chain_circuit, self.schedule)
        self.relation_chunks = relation_chunks(model, tokenizer, options["max_padded_tokens"])

    def _accumulate(self, documents, plans, timer, attempt):
        """Build/backpropagate one attempt; no model weight or optimiser state is changed."""
        model, device = self.model, self.model.device
        count = len(documents)
        attempt["physical"] = None
        states, definitions = [], []
        with timer("relation_definitions_forward"), torch.no_grad():
            for chunk in self.relation_chunks:
                states.append(_rng_state(device))
                definitions.append(encode_relation_chunk(model, chunk))
            relations = torch.cat(definitions)
        del definitions
        relations.requires_grad_()
        microbatches, flows = [], None
        supervised = False
        for index, physical in enumerate(plans):
            attempt["physical"] = index
            before = time.perf_counter()
            objective = batch_objective(model, documents, physical, relations, self.options, step=self.step,
                                        seed=self.seed, pad_id=self.tokenizer.pad_id, negatives=self.negatives,
                                        profile=timer, logical_documents=count)
            if objective.loss.requires_grad:
                with timer("backward"):
                    objective.loss.backward()
                supervised = True
            with timer("circuit_reach"):
                update = objective.flows()
            if update is not None:
                if flows is None:
                    flows = update
                else:
                    flows.add(update)
            metrics = objective.metrics
            metrics.update(microbatch=index, rows=sum(bool(row) for row in physical.placement), row_tokens=physical.tokens,
                           objective=float(objective.terms.per_document.sum().detach()) / count,
                           loss=float(objective.loss.detach()), seconds=time.perf_counter() - before)
            microbatches.append(metrics)
            del objective, update
        attempt["physical"] = None
        grad = relations.grad
        if grad is not None:
            devices = [device] if device.type == "cuda" else []
            # Differentiate the definition values seen by the loss, without advancing the RNG
            # a second time. Restoring each chunk also makes it independent of intervening draws.
            with timer("relation_definitions_backward"), torch.random.fork_rng(devices=devices):
                for chunk, state in zip(self.relation_chunks, states, strict=True):
                    _set_rng_state(device, state)
                    found = encode_relation_chunk(model, chunk)
                    if found.requires_grad:
                        found.backward(grad[chunk[-2]:chunk[-1]])
                    del found
        del relations, grad
        norm, unclipped_norm = 0., 0.
        if supervised:
            with timer("clip"):
                norm, unclipped_norm = clip_gradients(self.neural, self.schedule.settings["gradient_clip_norm"])
        return microbatches, flows, norm, unclipped_norm, supervised

    def update(self, documents):
        """One logical update, retrying allocation failures before either optimiser is stepped."""
        if not documents:
            raise ValueError("an update needs a nonempty logical batch")
        model, device = self.model, self.model.device
        model.train()
        timer = Timings(device, self.profile)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        plans = plan_training_batch(documents, self.limits, self.options["max_slots"])
        random_state = _rng_state(device)
        retries, attempt = 0, {}
        while True:
            self.neural.zero_grad(set_to_none=True)
            try:
                microbatches, flows, norm, unclipped_norm, supervised = self._accumulate(documents, plans, timer, attempt)
                break
            except torch.OutOfMemoryError as error:
                # Leave the exception scope before recovery: its traceback owns the failed graph.
                reason = str(error)
            self.neural.zero_grad(set_to_none=True)
            _set_rng_state(device, random_state)
            index = attempt["physical"]
            shared = index is None
            if shared:
                # Retry the shared pass with a smaller document plan when possible, without
                # changing the definition packing or blaming a particular document.
                index = max(range(len(plans)), key=lambda at: sum(map(len, plans[at].placement)))
            physical = plans[index]
            indices = [at for row in physical.placement for at in row]
            if len(indices) == 1:
                if shared:
                    raise torch.OutOfMemoryError(
                        f"Out-of-memory at update {self.step} outside a training microbatch: {reason}")
                record = documents[indices[0]].record
                raise torch.OutOfMemoryError(
                    f"Out-of-memory at update {self.step} with one document; "
                    f"source={record['source']} record_id={record['id']}: {reason}")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            plans[index:index + 1] = split_microbatch(documents, physical, self.limits, self.options["max_slots"])
            retries += 1
            logging.warning("Retrying update %s after out-of-memory: split %s documents", self.step, len(indices))
        # All graphs are gone. Allocation failures inside an optimiser step are fatal: retrying
        # after a partially applied AdamW/circuit step would not be the same update.
        circuit = None
        if supervised:
            with timer("step"):
                set_learning_rates(self.neural, self.schedule, self.step)
                self.neural.step()
                if model.same_entity_linker.block_exponent.grad is not None:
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
            "slots": sum(sum(batch["slots"]) for batch in microbatches),
            "objective": sum(batch["objective"] for batch in microbatches),
            "loss": sum(batch["loss"] for batch in microbatches),
            "microbatches": microbatches, "seconds": time.perf_counter() - started,
            "refinement": dict(refinement_metrics(microbatches), call_limit=training_call_limit(self.options),
                               call_floor=training_call_floor(self.options),
                               forced_completions=sum(batch["forced_completions"] for batch in microbatches)),
            "oom_retries": retries, "microbatch_split": [[at for row in plan.placement for at in row] for plan in plans],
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
                "neural_parameter_names": adamw_names(self.model, self.neural),
                "loader": loader_state, "next_step": self.step, "seed": self.seed, "schedule_end": self.schedule.end,
                "total_steps": self.total_steps, "packing": asdict(self.limits),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}

    def restore(self, snapshot: dict) -> dict:
        """Load a `snapshot()` value (read with `torch.load(..., weights_only=False)` from a trusted
        file) and return its loader state."""
        # A host may change the training call budget and floor when resuming the same model.
        budget = ("max_training_calls", "min_training_calls")
        saved_options = {key: value for key, value in snapshot["options"].items() if key not in budget}
        current_options = {key: value for key, value in self.options.items() if key not in budget}
        if snapshot["version"] != 1 or snapshot["config"] != self.model.config or saved_options != current_options:
            raise ValueError("the training snapshot was written under another configuration")
        if snapshot["schedule_end"] != self.schedule.end or snapshot["seed"] != self.seed:
            raise ValueError("the training snapshot was written under another schedule or seed")
        old_parameters = snapshot["model"]
        weights, renamed, fresh = self.model.prepare_checkpoint_weights(old_parameters)
        circuit = snapshot["circuit_optimizer"]
        self.checkpoint_upgrade = None
        warm_started = fresh & old_parameters.keys()
        removed = old_parameters.keys() - weights.keys() - renamed.keys()
        retired = removed | warm_started
        retained = {name: renamed.get(name, name) for name in old_parameters if name not in retired}
        adamw = migrate_adamw(self.model, self.neural, snapshot, retained, retired, fresh)
        self.model.load_state_dict(weights)
        if fresh or adamw["moments_reset"]:
            circuit_report = dict(completed="retained", pending="retained")
            reasons = []
            if "span_band.tail" in fresh:
                reasons.append("end leaves now condition on a canonical start")
            if any(name.startswith("keep.") and name != "keep.digest_first.weight" for name in warm_started):
                reasons.append("subject and object pointer pairs now each share one keep decision")
            if reasons:
                circuit_report.update(pending="reset", reason=" and ".join(reasons))
                circuit = dict(circuit, pending=None)
            if "actions.readout.recurrent.weight_hh" in fresh - warm_started:
                reasons.append("a private recurrent stop readout replaces the previous action scores")
            if any(name.startswith(DECISION_LIFTS) for name in fresh):
                reasons.append("decision readouts read normalised blocks through narrower two-layer scalar lifts and "
                               "start their new input columns at zero, and the revision readout no longer repeats "
                               "its unnormalised content blocks")
            if adamw["moments_reset"]:
                reasons.append("the decision networks left the global gradient clip")
            self.checkpoint_upgrade = dict(
                source_step=snapshot["next_step"], retained=retained, retired=sorted(retired), fresh=sorted(fresh),
                warm_started=sorted(warm_started), adamw=adamw, reset_reason=" and ".join(reasons),
                circuit=circuit_report)
            if "migration" in snapshot:
                self.checkpoint_upgrade["previous"] = snapshot["migration"]
        self.restore_circuit(circuit)
        self.step = snapshot["next_step"]
        self.restore_rng(snapshot)
        return snapshot["loader"]

    def restore_circuit(self, state):
        # A checkpoint can be read on the CPU without duplicating all model weights on the GPU.
        # Unlike AdamW, the circuit optimiser does not move its tensors when loading a state.
        circuit = state.copy()
        move = lambda values: tuple(value.to(self.model.device) for value in values)
        if (pending := circuit["pending"]) is not None:
            circuit["pending"] = replace(pending, positive=move(pending.positive), negative=move(pending.negative),
                                         reach=move(pending.reach))
        if circuit["momentum"] is not None:
            circuit["momentum"] = {name: move(values) for name, values in circuit["momentum"].items()}
        self.circuit.load_state_dict(circuit)

    def restore_rng(self, snapshot):
        torch.set_rng_state(snapshot["torch_rng"])
        if self.model.device.type == "cuda" and snapshot["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(snapshot["cuda_rng"])
