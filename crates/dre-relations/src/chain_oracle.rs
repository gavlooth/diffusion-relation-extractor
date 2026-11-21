//! Host f64 reference for the chain circuit by enumeration of every fact sequence
//! of a toy document (tests only). Independent of the device code: transitions are
//! materialised as RowNorm(W ⊙ exp G) and every sequence's mass is a product of
//! explicit matrices.
use burn::prelude::*;
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::chain_circuit::{CHAIN_FIELDS, ChainCall, ChainDocument, ChainEvidence, FieldEvidence, TupleSet, VirtualEvidence};
use crate::plan::float;

pub(crate) type Tuple = [usize; CHAIN_FIELDS];

/// One toy document. Weights are linear; `*_base` give the local normalisers, so a
/// flow check can move one weight with every normaliser held.
#[derive(Debug, Clone)]
pub(crate) struct Toy {
    pub slots: usize,
    pub states: usize,
    pub groups: usize,
    /// log ψ/γ `[field][slot][value]`, −∞ outside the support.
    pub potential: [Vec<Vec<f64>>; CHAIN_FIELDS],
    /// log π `[field][value][state]`.
    pub table: [Vec<Vec<f64>>; CHAIN_FIELDS],
    pub initial: Vec<f64>,
    pub transition: Vec<Vec<f64>>,
    pub stop: Vec<f64>,
    pub cont: Vec<f64>,
    pub stop_initial: [f64; 2],
    pub initial_base: Vec<f64>,
    pub transition_base: Vec<Vec<f64>>,
    pub stop_base: Vec<f64>,
    pub cont_base: Vec<f64>,
    pub stop_initial_base: [f64; 2],
    /// log-gates `[slot][g][c]`, stop log-gates `[slot][g]`, initial `[G+1]`.
    pub gates: Vec<Vec<Vec<f64>>>,
    pub stop_gates: Vec<Vec<f64>>,
    pub initial_gates: Vec<f64>,
    /// κλ log m `[field][slot][value]` and each field's EMPTY / ⊥ factor `[slot][field]`.
    pub virtual_values: Option<[Vec<Vec<f64>>; CHAIN_FIELDS]>,
    pub virtual_end: Option<Vec<[f64; CHAIN_FIELDS]>>,
}

fn normalised(values: Vec<f64>) -> Vec<f64> { let total: f64 = values.iter().sum(); values.into_iter().map(|v| v / total).collect() }

impl Toy {
    /// Relation axis `relations` with index 0 the inventory's no-relation (ψ = −∞);
    /// endpoint axis `width`.
    pub fn random(seed: u64, slots: usize, states: usize, groups: usize, relations: usize, width: usize, soft: bool) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut normal = |scale: f64| (rng.random::<f64>() * 2.0 - 1.0) * scale;
        let potential = std::array::from_fn(|field| (0..slots).map(|_| {
            let classes = if field == 0 { relations } else { width };
            (0..classes).map(|v| if field == 0 && v == 0 { f64::NEG_INFINITY } else { normal(1.5) }).collect()
        }).collect());
        let table = std::array::from_fn(|field| {
            let classes = if field == 0 { relations } else { width };
            (0..classes).map(|_| (0..states).map(|_| normal(1.0)).collect()).collect()
        });
        let initial = normalised((0..states).map(|_| normal(0.8).exp()).collect());
        let transition: Vec<Vec<f64>> = (0..states).map(|_| normalised((0..states).map(|_| normal(1.2).exp()).collect())).collect();
        let stop: Vec<f64> = (0..states).map(|_| 0.15 + 0.6 * (normal(1.0) * 0.5 + 0.5)).collect();
        let cont: Vec<f64> = stop.iter().map(|s| 1.0 - s).collect();
        let s0 = 0.3;
        let gates = (0..slots).map(|_| (0..groups).map(|_| (0..groups).map(|_| normal(0.9)).collect()).collect()).collect();
        let stop_gates = (0..slots).map(|_| (0..groups).map(|_| normal(0.9)).collect()).collect();
        let initial_gates = (0..=groups).map(|_| normal(0.7)).collect();
        let (virtual_values, virtual_end) = if soft {
            (Some(std::array::from_fn(|field| (0..slots).map(|_| {
                let classes = if field == 0 { relations } else { width };
                (0..classes).map(|v| if field == 0 && v == 0 { 0.0 } else { normal(0.6) }).collect()
            }).collect())), Some((0..slots).map(|_| std::array::from_fn(|_| normal(0.4))).collect()))
        } else { (None, None) };
        Self { slots, states, groups, potential, table,
            initial_base: initial.clone(), transition_base: transition.clone(), stop_base: stop.clone(), cont_base: cont.clone(),
            stop_initial_base: [s0, 1.0 - s0],
            initial, transition, stop, cont, stop_initial: [s0, 1.0 - s0],
            gates, stop_gates, initial_gates, virtual_values, virtual_end }
    }

    pub fn group(&self, state: usize) -> usize { state / (self.states / self.groups) }
    pub fn relations(&self) -> usize { self.potential[0][0].len() }
    pub fn width(&self) -> usize { self.potential[1][0].len() }

    /// Eq. (10) leaf g_z(v).
    pub fn leaf(&self, slot: usize, field: usize, state: usize, value: usize) -> f64 {
        let score = |v: usize| self.potential[field][slot][v] + self.table[field][v][state];
        let total: f64 = (0..self.potential[field][slot].len()).map(|v| score(v).exp()).sum();
        score(value).exp() / total
    }

    /// Gated transition W_i(z, z′) of slot i (Eq. (11)).
    pub fn transfer(&self, slot: usize, from: usize, to: usize) -> f64 {
        let gate = |a: usize, b: usize| self.gates[slot][self.group(a)][self.group(b)].exp();
        let total: f64 = (0..self.states).map(|b| self.transition_base[from][b] * gate(from, b)).sum();
        self.transition[from][to] * gate(from, to) / total
    }

    /// Gated (stop, continue) at boundary c ≥ 1 after state z; forced at the count.
    pub fn stop_at(&self, boundary: usize, state: usize) -> (f64, f64) {
        if boundary == self.slots { return (1.0, 0.0); }
        let gate = self.stop_gates[boundary][self.group(state)].exp();
        let total = self.stop_base[state] * gate + self.cont_base[state];
        (self.stop[state] * gate / total, self.cont[state] / total)
    }

    pub fn stop_first(&self) -> (f64, f64) {
        let gate = self.initial_gates[self.groups].exp();
        let total = self.stop_initial_base[0] * gate + self.stop_initial_base[1];
        (self.stop_initial[0] * gate / total, self.stop_initial[1] / total)
    }

    pub fn initial_law(&self) -> Vec<f64> {
        let gate = |z: usize| self.initial_gates[self.group(z)].exp();
        let total: f64 = (0..self.states).map(|z| self.initial_base[z] * gate(z)).sum();
        (0..self.states).map(|z| self.initial[z] * gate(z) / total).collect()
    }

    /// Every positive tuple: relations with finite ψ at slot 0 (the toy's domain is
    /// the same for every slot), every endpoint value.
    pub fn tuples(&self) -> Vec<Tuple> {
        let mut out = Vec::new();
        let width = self.width();
        for r in (0..self.relations()).filter(|&r| self.potential[0][0][r].is_finite()) {
            for code in 0..width.pow(4) {
                out.push([r, code % width, code / width % width, code / width.pow(2) % width, code / width.pow(3)]);
            }
        }
        out
    }

    pub fn sequences(&self) -> Vec<Vec<Tuple>> {
        let tuples = self.tuples();
        let mut all = vec![Vec::new()];
        let mut frontier = vec![Vec::new()];
        for _ in 0..self.slots {
            let mut next = Vec::new();
            for sequence in &frontier { for tuple in &tuples { let mut s: Vec<Tuple> = sequence.clone(); s.push(*tuple); next.push(s); } }
            all.extend(next.iter().cloned());
            frontier = next;
        }
        all
    }

    /// The circuit's probability of a complete sequence (its length is the count).
    pub fn probability(&self, sequence: &[Tuple]) -> f64 {
        let (stop0, cont0) = self.stop_first();
        if sequence.is_empty() { return stop0; }
        let mut message: Vec<f64> = self.initial_law().into_iter().map(|p| p * cont0).collect();
        for (slot, tuple) in sequence.iter().enumerate() {
            if slot > 0 { message = self.step(slot, &message); }
            for field in 0..CHAIN_FIELDS {
                for z in 0..self.states { message[z] *= self.leaf(slot, field, z, tuple[field]); }
                if field < CHAIN_FIELDS - 1 { message = self.step(slot, &message); }
            }
            let boundary = slot + 1;
            if boundary == sequence.len() {
                return (0..self.states).map(|z| message[z] * self.stop_at(boundary, z).0).sum();
            }
            for z in 0..self.states { message[z] *= self.stop_at(boundary, z).1; }
        }
        unreachable!()
    }

    fn step(&self, slot: usize, message: &[f64]) -> Vec<f64> {
        (0..self.states).map(|to| (0..self.states).map(|from| message[from] * self.transfer(slot, from, to)).sum()).collect()
    }

    /// Soft-evidence weight of a sequence under a conditioning state: fields hidden
    /// in the condition weigh their value, or their EMPTY / ⊥ factor in EMPTY slots.
    pub fn soft_weight(&self, sequence: &[Tuple], condition: &ChainEvidence) -> f64 {
        let (Some(values), Some(end)) = (&self.virtual_values, &self.virtual_end) else { return 1.0 };
        let mut log = 0.0;
        for slot in 0..self.slots {
            for field in 0..CHAIN_FIELDS {
                if condition.fields[slot][field] != FieldEvidence::Hidden { continue; }
                log += if slot < sequence.len() { values[field][slot][sequence[slot][field]] } else { end[slot][field] };
            }
        }
        log.exp()
    }

    pub fn holds(set: &TupleSet, tuple: &Tuple) -> bool {
        set.relations.contains(&tuple[0]) && set.subjects.contains(&[tuple[1], tuple[2]]) && set.objects.contains(&[tuple[3], tuple[4]])
    }

    pub fn contains(evidence: &ChainEvidence, sequence: &[Tuple]) -> bool {
        let count = sequence.len();
        for (slot, fields) in evidence.fields.iter().enumerate() {
            for (field, value) in fields.iter().enumerate() {
                if let FieldEvidence::Values(values) = value {
                    if slot >= count || !values.contains(&sequence[slot][field]) { return false; }
                }
            }
        }
        if evidence.stopped_by.is_some_and(|slot| count > slot) { return false; }
        if evidence.continues_through.is_some_and(|slot| count <= slot) { return false; }
        if sequence.iter().any(|tuple| evidence.absent.iter().any(|set| Self::holds(set, tuple))) { return false; }
        if let Some(gap) = &evidence.gap_constraint {
            let mut previous = None;
            for (k, &position) in gap.positions.iter().enumerate() {
                let start = previous.map_or(0, |p: usize| p + 1);
                if (start..position.min(count)).any(|slot| Self::holds(&gap.facts[k], &sequence[slot])) { return false; }
                previous = Some(position);
            }
        }
        if let Some(mentions) = &evidence.supplied_mentions {
            if sequence.iter().any(|t| !mentions.contains(&[t[1], t[2]]) || !mentions.contains(&[t[3], t[4]])) { return false; }
        }
        true
    }

    /// log Σ_{x ∈ evidence} P(x) · soft weight under `condition`.
    pub fn log_mass(&self, evidence: &ChainEvidence, condition: &ChainEvidence) -> f64 {
        self.sequences().iter().filter(|s| Self::contains(evidence, s))
            .map(|s| self.probability(s) * self.soft_weight(s, condition)).sum::<f64>().ln()
    }

    /// The device call for this toy as one document in one row.
    pub fn call(&self, device: &Device) -> ChainCall {
        let (slots, states, groups) = (self.slots, self.states, self.groups);
        let width = states / groups;
        let flat3 = |rows: &Vec<Vec<f64>>| rows.iter().flatten().map(|&v| v as f32).collect::<Vec<_>>();
        let potentials = std::array::from_fn(|field| {
            let classes = self.potential[field][0].len();
            float(flat3(&self.potential[field]), [1, slots, classes], device)
        });
        let tables = std::array::from_fn(|field| {
            let classes = self.table[field].len();
            float(flat3(&self.table[field]), [1, classes, states], device)
        });
        let gates = float(self.gates.iter().flatten().flatten().map(|&v| v.exp() as f32).collect(), [1, slots, groups, groups], device);
        let stop_gates = float((0..slots).flat_map(|slot| (0..states).map(move |z| self.stop_gates[slot][z / width] as f32)).collect(),
            [1, slots, states], device);
        let initial_gates = float((0..states).map(|z| self.initial_gates[z / width] as f32).collect(), [1, states], device);
        let stop_initial_gate = float(vec![self.initial_gates[groups] as f32], [1], device);
        let virtual_evidence = self.virtual_values.as_ref().map(|values| VirtualEvidence {
            values: std::array::from_fn(|field| float(flat3(&values[field]), [1, slots, values[field][0].len()], device)),
            end: float(self.virtual_end.as_ref().unwrap().iter().flatten().map(|&v| v as f32).collect(), [1, slots, CHAIN_FIELDS], device),
        });
        let logit = |p: f64| (p / (1.0 - p)).ln() as f32;
        ChainCall {
            documents: vec![ChainDocument { row: 0, slots: (0..slots).collect() }], counts: vec![slots], ends: vec![crate::plan::CanvasEnd::Cap],
            potentials, tables, gates, stop_gates, initial_gates, stop_initial_gate, virtual_evidence,
            log_initial: float(self.initial.iter().map(|p| p.ln() as f32).collect(), [states], device),
            log_transition: float(self.transition.iter().flatten().map(|p| p.ln() as f32).collect(), [states, states], device),
            stop: float(self.stop.iter().map(|&p| logit(p)).collect(), [states], device),
            stop_initial: float(vec![logit(self.stop_initial[0])], [1], device),
            groups, rows: 1, queries: slots, temperature: 1.0, byte_sums: None,
        }
    }
}

impl Toy {
    /// The first `slots` slots of this toy (H054's canvas of a capped document): every per-slot
    /// table cut, everything else shared.
    pub fn truncated(&self, slots: usize) -> Self {
        let cut = |rows: &Vec<Vec<f64>>| rows[..slots].to_vec();
        Self {
            slots,
            potential: self.potential.each_ref().map(cut),
            gates: self.gates[..slots].to_vec(), stop_gates: cut(&self.stop_gates),
            virtual_values: self.virtual_values.as_ref().map(|values| values.each_ref().map(cut)),
            virtual_end: self.virtual_end.as_ref().map(|end| end[..slots].to_vec()),
            ..self.clone()
        }
    }

    /// The same toy with chain positions from `edge` on unobserved: no soft evidence there.
    pub fn unobserved_from(&self, edge: usize) -> Self {
        let mut toy = self.clone();
        let off = |slot: usize, field: usize| slot * CHAIN_FIELDS + field >= edge;
        if let (Some(values), Some(end)) = (toy.virtual_values.as_mut(), toy.virtual_end.as_mut()) {
            for slot in 0..self.slots {
                for field in (0..CHAIN_FIELDS).filter(|&field| off(slot, field)) {
                    values[field][slot].iter_mut().for_each(|v| *v = 0.0);
                    end[slot][field] = 0.0;
                }
            }
        }
        toy
    }
}

impl Toy {
    /// Plan §B4 state split: state z becomes `copies` states z·c … z·c + c − 1 with
    /// ρ/c, W/c per copy, s unchanged and the leaf row copied; the gate grid keeps
    /// its groups (group g covers the copies of the old states in g).
    pub fn split(&self, copies: usize) -> Self {
        let states = self.states * copies;
        let old = |z: usize| z / copies;
        let spread = |values: &Vec<f64>| (0..states).map(|z| values[old(z)] / copies as f64).collect::<Vec<_>>();
        let keep = |values: &Vec<f64>| (0..states).map(|z| values[old(z)]).collect::<Vec<_>>();
        let matrix = |w: &Vec<Vec<f64>>| (0..states).map(|a| (0..states).map(|b| w[old(a)][old(b)] / copies as f64).collect()).collect();
        Self {
            states,
            table: self.table.each_ref().map(|rows| rows.iter().map(|row| keep(row)).collect()),
            initial: spread(&self.initial), initial_base: spread(&self.initial_base),
            transition: matrix(&self.transition), transition_base: matrix(&self.transition_base),
            stop: keep(&self.stop), cont: keep(&self.cont), stop_base: keep(&self.stop_base), cont_base: keep(&self.cont_base),
            ..self.clone()
        }
    }

    /// `copies` identical documents, one per row.
    pub fn call_repeated(&self, device: &Device, copies: usize) -> ChainCall {
        let one = self.call(device);
        let cat3 = |t: &Tensor<3>| Tensor::cat(vec![t.clone(); copies], 0);
        ChainCall {
            documents: (0..copies).map(|row| ChainDocument { row, slots: (0..self.slots).collect() }).collect(),
            counts: vec![self.slots; copies], ends: vec![crate::plan::CanvasEnd::Cap; copies],
            potentials: one.potentials.each_ref().map(cat3), tables: one.tables.each_ref().map(cat3),
            gates: Tensor::cat(vec![one.gates.clone(); copies], 0), stop_gates: cat3(&one.stop_gates),
            initial_gates: Tensor::cat(vec![one.initial_gates.clone(); copies], 0),
            stop_initial_gate: Tensor::cat(vec![one.stop_initial_gate.clone(); copies], 0),
            virtual_evidence: one.virtual_evidence.as_ref().map(|v| VirtualEvidence { values: v.values.each_ref().map(cat3), end: cat3(&v.end) }),
            rows: copies, ..one
        }
    }

    /// Leftmost alignment of the labelled facts in a sequence, if it contains them.
    pub fn alignment(sequence: &[Tuple], facts: &[TupleSet]) -> Option<Vec<usize>> {
        let mut positions = Vec::new();
        for (slot, tuple) in sequence.iter().enumerate() {
            if positions.len() < facts.len() && Self::holds(&facts[positions.len()], tuple) { positions.push(slot); }
        }
        (positions.len() == facts.len()).then_some(positions)
    }

    /// Sequences of the observed event E of plan §A1.7 with their probabilities.
    pub fn subsequence_event(&self, facts: &[TupleSet], absent: &[TupleSet]) -> Vec<(Vec<Tuple>, Vec<usize>, f64)> {
        let hidden = ChainEvidence::hidden(self.slots);
        self.sequences().into_iter().filter_map(|s| {
            if s.iter().any(|t| absent.iter().any(|set| Self::holds(set, t))) { return None; }
            let positions = Self::alignment(&s, facts)?;
            let p = self.probability(&s) * self.soft_weight(&s, &hidden);
            Some((s, positions, p))
        }).collect()
    }
}
