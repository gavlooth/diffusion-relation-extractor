use std::time::Instant;

use burn::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chain_circuit::ChainUniforms;

use super::head::RevisionHead;
use crate::coupled_revision::{RepeatPenalty as Repeat, WeightedPass};

#[path = "cost/fixture.rs"]
mod fixture;
#[path = "cost/readout.rs"]
mod readout;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct Case {
    pub id: String,
    pub rows: usize,
    pub tokens: usize,
    pub queries: usize,
    pub byte_classes: Option<usize>,
    pub labels: Option<usize>,
    pub documents: Vec<CaseDocument>,
    #[serde(default)]
    pub extraction: bool,
    #[serde(default)]
    pub sparse_actions: bool,
    pub relay_slots: Option<usize>,
    pub relay_width: Option<usize>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(super) struct CaseDocument {
    pub row: usize,
    pub first_token: usize,
    pub tokens: usize,
    pub slots: usize,
    pub exclusion_count: Option<usize>,
    pub slot_exclusion_counts: Option<Vec<usize>>,
    pub repeat_excluded_slots: Option<usize>,
    pub alias_fanout: Option<usize>,
}

impl Case {
    fn triplet_layout(&self) -> Result<Self, String> {
        let mut row_end = vec![0usize; self.rows];
        let mut row_slots = vec![0usize; self.rows];
        for document in &self.documents {
            if document.row >= self.rows || document.first_token != row_end[document.row] {
                return Err("invalid source placement in manifest".into());
            }
            row_end[document.row] += document.tokens;
            row_slots[document.row] += document.slots;
            if row_end[document.row] > self.tokens || row_slots[document.row] > self.queries {
                return Err("manifest document exceeds the packed rectangle".into());
            }
        }
        let mut layout = self.clone();
        if !self.extraction {
            // Training unpacks the source banks to one document per row before denoising.
            layout.rows = self.documents.len();
            layout.tokens = self
                .documents
                .iter()
                .map(|document| document.tokens)
                .max()
                .unwrap_or(0);
            layout.queries = self
                .documents
                .iter()
                .map(|document| document.slots)
                .max()
                .unwrap_or(0);
            for (row, document) in layout.documents.iter_mut().enumerate() {
                document.row = row;
                document.first_token = 0;
            }
        }
        Ok(layout)
    }

    fn pools_four_trajectories(&self) -> bool {
        self.id == "stress-4x256"
            && self.rows == 4
            && self.documents.len() == 4
            && self.documents.iter().enumerate().all(|(row, doc)| {
                doc.row == row
                    && doc.first_token == 0
                    && doc.tokens == self.documents[0].tokens
                    && doc.alias_fanout == self.documents[0].alias_fanout
            })
    }
}

struct Timings<'a, F> {
    device: &'a Device,
    cutoff: Instant,
    phases: Vec<Value>,
    record: &'a mut F,
    peak_committed_bytes: u64,
    peak_reserved_bytes: u64,
    sampled_peak_live_allocated_bytes: u64,
}

fn memory() -> (u64, u64, u64, u64, u64) {
    use burn::cubecl::{Device as CubeDevice, MemoryScope, cuda::*};
    let backing = cuda_memory_usage();
    let client = CubeDevice::from(CudaDevice::default()).client();
    let live = client.memory_report(MemoryScope::Device).usage();
    (
        backing.committed_bytes,
        backing.peak_committed_bytes,
        backing.reserved_bytes,
        backing.peak_reserved_bytes,
        live.bytes_in_use,
    )
}

impl<F: FnMut(Value)> Timings<'_, F> {
    fn run<T>(
        &mut self,
        phase: &'static str,
        work: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        if Instant::now() >= self.cutoff {
            return Err(format!("measurement window ended before {phase}"));
        }
        let sync = |device: &Device| device.sync().map_err(|error| format!("{error:?}"));
        sync(self.device)?;
        burn::cubecl::cuda::reset_cuda_memory_peaks();
        let before = memory();
        let columns_before = dre_core::profile::column_counts();
        let reads_before = dre_core::profile::host_readback_counts();
        // Keep the result alive through the sync and memory snapshot.
        let start = Instant::now();
        let result = work();
        let synchronized = sync(self.device);
        let seconds = start.elapsed().as_secs_f64();
        let after = memory();
        let columns = dre_core::profile::column_counts().since(columns_before);
        let column_work = dre_core::profile::COLUMN_COUNT_NAMES
            .into_iter()
            .zip(columns.0)
            .map(|(name, count)| (name.to_string(), json!(count)))
            .collect::<serde_json::Map<_, _>>();
        let reads = dre_core::profile::host_readback_counts().since(reads_before);
        self.peak_committed_bytes = self.peak_committed_bytes.max(after.1);
        self.peak_reserved_bytes = self.peak_reserved_bytes.max(after.3);
        let sampled_live = before.4.max(after.4);
        self.sampled_peak_live_allocated_bytes =
            self.sampled_peak_live_allocated_bytes.max(sampled_live);
        let error = result
            .as_ref()
            .err()
            .or_else(|| synchronized.as_ref().err());
        let evidence = json!({
            "phase": phase,
            "seconds": seconds,
            "live_allocated_bytes_before": before.4,
            "live_allocated_bytes_after": after.4,
            "sampled_peak_live_allocated_bytes": sampled_live,
            "peak_allocated_backing_bytes": after.1,
            "peak_committed_bytes": after.1,
            "peak_reserved_bytes": after.3,
            "committed_bytes_before": before.0,
            "committed_bytes_after": after.0,
            "reserved_bytes_before": before.2,
            "reserved_bytes_after": after.2,
            "circuit_column_work": column_work,
            "host_readbacks": {"calls": reads.calls, "seconds": reads.seconds},
            "error": error,
        });
        (self.record)(evidence.clone());
        self.phases.push(evidence);
        synchronized?;
        if Instant::now() > self.cutoff {
            return Err(format!("measurement window elapsed during {phase}"));
        }
        result
    }
}

pub(super) fn measure_case(
    case: &Case,
    device: &Device,
    cutoff: Instant,
    record: &mut impl FnMut(Value),
) -> Result<Value, String> {
    let labels = case.labels.ok_or("missing relation axis")?;
    let triplet_layout = case.triplet_layout()?;
    let rows = triplet_layout.rows;
    let queries = triplet_layout.queries;
    let mut time = Timings {
        device,
        cutoff,
        phases: Vec::new(),
        record,
        peak_committed_bytes: 0,
        peak_reserved_bytes: 0,
        sampled_peak_live_allocated_bytes: 0,
    };
    let (fixture, revision) = time.run("synthetic_fixture", || {
        device.seed(162);
        Ok((
            fixture::Fixture::new(&triplet_layout, device)?,
            RevisionHead::new(&device.clone().autodiff()),
        ))
    })?;
    let (original, pre, pinned, reduced, actions, requested) = time
        .run("held_preopening_setup", || {
            fixture.preopening(&triplet_layout)
        })?;

    let old_phase = time.phases.len();
    let (domains, physical_geometry) = fixture.physical_axes();
    if !case.extraction {
        let prepass = time.run("baseline_preopening_condition", || {
            Ok(pre.call.condition_pass(&pinned))
        })?;
        let held = original.held_rows(&pre);
        let eligible = vec![true; pre.call.documents().len()];
        let (old_output, held_laws) = time.run("baseline_held_margin_and_revision", || {
            fixture
                .baseline_head
                .remask_logits_with_held_laws(&pre, &original, &prepass, &held, &eligible)
        })?;
        drop(time.run("baseline_revision_backward", || {
            Ok(old_output.mean().backward())
        })?);
        drop(time.run("baseline_leave_one_out", || {
            fixture.select_held_laws(held_laws, &requested)
        })?);
        drop(held);
        drop(prepass);
    }
    let baseline_seconds = time.phases[old_phase..]
        .iter()
        .map(|phase| phase["seconds"].as_f64().unwrap())
        .sum::<f64>();

    let owner_count = rows * queries;
    let (revision_input, output) = time.run("revision_head_forward", || {
        let input = Tensor::<2>::random(
            [owner_count, 537],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            &device.clone().autodiff(),
        )
        .require_grad();
        Ok((input.clone(), revision.forward(input)))
    })?;
    let release_mask = time.run("release_condition_and_canonical_marginals", || {
        let pass = pre.call.condition_pass(&reduced);
        let marginals = pass.canonical_marginals(&fixture.reference)?;
        Ok(pre.soft_mask(&marginals, &fixture.reference))
    })?;
    let mut reopened = original.clone();
    fixture.release(&mut reopened, &actions)?;
    reopened.set_soft_mask(release_mask);

    // Time both intervention networks separately from the normal content network.
    let content = time.run("scheduled_content_step", || fixture.step(&reopened))?;
    let keep = time.run("teacher_keep_detached_step", || fixture.step(&original))?;
    let teacher_actions = fixture::teacher_actions(&actions);
    let teacher_reduced = fixture.released_evidence(&original, &pinned, &teacher_actions);
    let teacher_mask = time.run("teacher_release_condition_and_canonical_marginals", || {
        let pass = pre.call.condition_pass(&teacher_reduced);
        let marginals = pass.canonical_marginals(&fixture.reference)?;
        Ok(pre.soft_mask(&marginals, &fixture.reference))
    })?;
    drop(pre);
    let mut teacher_state = original.clone();
    fixture.release(&mut teacher_state, &teacher_actions)?;
    teacher_state.set_soft_mask(teacher_mask);
    let revise = time.run("teacher_reopen_detached_step", || {
        fixture.step(&teacher_state)
    })?;
    drop(teacher_state);

    let keep_uniforms = ChainUniforms::from_seed(162, keep.call.documents());
    let keep_draw = time.run("teacher_keep_condition_and_ffbs", || {
        let pass = keep.call.condition_pass(&pinned);
        Ok(keep.call.sample(&pass, &keep_uniforms))
    })?;
    drop(keep);

    let pass = time.run("teacher_reopen_weighted_condition", || {
        Ok(WeightedPass::new(
            &revise.call,
            &teacher_reduced,
            &teacher_actions,
        ))
    })?;
    let weighted_program_rows = pass.program_rows();
    let reopen_draw = time.run("teacher_reopen_weighted_ffbs", || {
        Ok(pass.sample_weighted(&keep_uniforms))
    })?;
    let ratio = time.run("paired_strength_partitions", || {
        let gold = fixture::sample_events(
            &reopen_draw,
            revise.call.documents(),
            &fixture.reference,
            queries,
            labels - 1,
            fixture::DrawQueries::Reopened(&teacher_actions),
        )?;
        let pairs = fixture::paired_events(&teacher_actions, gold);
        Ok(pass.strengths(&pairs))
    })?;
    let (ratio_count, strength_gradient) = fixture::strength_gradients(
        &teacher_actions,
        &ratio,
        revise.call.documents(),
        rows,
        queries,
        device,
    )?;
    drop(pass);
    drop(revise);

    let gradients = time.run("revision_head_backward", || {
        use burn::tensor::activation::softplus;
        let gains = output.clone().narrow(1, 0, 3);
        let strengths = softplus(output.narrow(1, 3, 3), 1.0);
        let loss = (gains.clone() * gains).mean() + (strengths * strength_gradient).mean();
        let gradients = loss.backward();
        revision_input
            .grad(&gradients)
            .ok_or("revision input has no gradient".into())
    })?;
    drop(gradients);

    let pass = time.run("scheduled_weighted_condition", || {
        Ok(WeightedPass::new(&content.call, &reduced, &actions))
    })?;
    let pending = time.run("scheduled_weighted_ffbs", || {
        Ok(pass.sample_weighted(&ChainUniforms::from_seed(163, content.call.documents())))
    })?;
    let grouped = time.run("grouped_alone_and_dependence", || {
        let groups = fixture::sample_events(
            &pending,
            content.call.documents(),
            &fixture.reference,
            queries,
            labels - 1,
            fixture::DrawQueries::Refinement(&actions),
        )?;
        Ok(pass.grouped_alone_and_dependence(&groups))
    })?;
    let (unit_passes, candidate_events) = fixture::check_grouped(&grouped)?;
    let normalizer_range = time.run("weighted_canonical_feedback", || {
        let _feedback = pass.canonical_marginals(&fixture.reference)?;
        fixture::log_evidence_range(pass.log_evidence())
    })?;
    let legal_projection = if case.extraction {
        let scores = time.run("terminal_fact_scores", || {
            let facts = fixture::sample_events(
                &pending,
                content.call.documents(),
                &fixture.reference,
                queries,
                labels - 1,
                fixture::DrawQueries::AllFacts,
            )?;
            Ok(pass.grouped_alone_and_dependence(&facts))
        })?;
        time.run("terminal_legal_projection", || {
            readout::project(
                &pending,
                content.call.documents(),
                &fixture.reference,
                queries,
                labels,
                &scores,
                case.pools_four_trajectories(),
            )
        })?
    } else {
        Value::Null
    };

    let selected_slots = actions.iter().map(Vec::len).sum::<usize>();
    let teacher_slots = teacher_actions.iter().map(Vec::len).sum::<usize>();
    let teacher_units = fixture::action_counts(&teacher_actions);
    let scalar_exclusion_entries = pinned
        .iter()
        .map(|document| {
            document.absent.len() + document.slot_absent.iter().map(Vec::len).sum::<usize>()
        })
        .sum::<usize>();
    let repeat_excluded_slots = case
        .documents
        .iter()
        .filter_map(|doc| doc.repeat_excluded_slots)
        .sum::<usize>();
    let paired_returns = keep_draw
        .documents
        .iter()
        .zip(&reopen_draw.documents)
        .map(|(keep, reopen)| {
            keep.facts
                .iter()
                .zip(&reopen.facts)
                .zip(keep.endpoints.iter().zip(&reopen.endpoints))
                .filter(|((a, b), (x, y))| a != b || x != y)
                .count()
        })
        .sum::<usize>();
    let total_seconds = time
        .phases
        .iter()
        .map(|phase| phase["seconds"].as_f64().unwrap())
        .sum::<f64>();
    Ok(json!({
        "case": case.id,
        "shape": case,
        "triplet_shape": triplet_layout,
        "real_slots": fixture.plan.slot_count(),
        "physical_geometry": physical_geometry,
        "relation_domains": domains,
        "states": 1024,
        "gate_groups": 32,
        "standalone_tensor_bytes_fp32": {
            "source_bank_each": rows * triplet_layout.tokens * 512 * 4,
            "revision_input": owner_count * 537 * 4,
            "revision_hidden_both": owner_count * 2 * 1024 * 4,
            "revision_output": owner_count * 6 * 4,
            "circuit_message_each": content.call.documents().len() * queries * 1024 * 4,
        },
        "selected_slots": selected_slots,
        "exclusion_entries": scalar_exclusion_entries,
        "repeat_excluded_slots": repeat_excluded_slots,
        "candidate_events": candidate_events,
        "candidate_unit_passes": unit_passes,
        "candidate_forward_sweeps": grouped.forward_sweeps,
        "candidate_backward_sweeps": grouped.backward_sweeps,
        "weighted_program_rows": weighted_program_rows,
        "scheduled_program_rows": pass.program_rows(),
        "paired_intervention_slots": teacher_slots,
        "paired_intervention_units": teacher_units,
        "paired_eligible_ratios": ratio_count,
        "paired_changed_slots": paired_returns,
        "weighted_log_normalizer_range": normalizer_range,
        "projection":legal_projection,
        "baseline_component_seconds": baseline_seconds,
        "total_component_seconds": total_seconds,
        "peak_committed_bytes": time.peak_committed_bytes,
        "peak_reserved_bytes": time.peak_reserved_bytes,
        "sampled_peak_live_allocated_bytes": time.sampled_peak_live_allocated_bytes,
        "live_allocated_upper_limit_bytes": time.peak_committed_bytes,
        "phases": time.phases,
    }))
}
