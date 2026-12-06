//! Sparse tiny-support reference for field-wise ordered contractions, not a runtime kernel.
use super::{Toy, Tuple, CHAIN_FIELDS};
use std::collections::{BTreeMap, HashMap};

// Rows contain only nonzero edges, sorted by (unique) destination. Keep the
// column count explicitly: some destinations may be absent for this digit.
type Row = Vec<(usize, f64)>;
#[derive(Clone)]
struct Matrix {
    rows: Vec<Row>,
    cols: usize,
}

impl Matrix {
    fn scalar(value: f64) -> Self {
        Self { rows: vec![if value == 0.0 { vec![] } else { vec![(0, value)] }], cols: 1 }
    }
}

type Core = Vec<Matrix>;
struct Fields(Vec<Core>);

impl Fields {
    fn constant(sizes: &[usize; CHAIN_FIELDS], value: f64) -> Self {
        Self(sizes.iter().enumerate().map(|(f, &n)| {
            vec![Matrix::scalar(if f == 0 { value } else { 1.0 }); n]
        }).collect())
    }

    /// Keep the intersection of the forward- and backward-reachable links.
    fn remove_unreachable(mut self, sizes: &[usize; CHAIN_FIELDS]) -> Self {
        let mut kept = vec![vec![true]];
        for core in &self.0 {
            let mut next = vec![false; core[0].cols];
            for m in core {
                for (row, &present) in m.rows.iter().zip(kept.last().unwrap()) {
                    if present { for &(j, _) in row { next[j] = true; } }
                }
            }
            kept.push(next);
        }
        if !kept[CHAIN_FIELDS][0] { return Self::constant(sizes, 0.0); }
        for (f, core) in self.0.iter_mut().enumerate().rev() {
            let (prev, next) = kept.split_at_mut(f + 1);
            let mut cols = 0;
            let remap: Vec<_> = next[0].iter().map(|&keep| {
                let j = cols;
                cols += usize::from(keep);
                keep.then_some(j)
            }).collect();
            for (i, keep) in prev[f].iter_mut().enumerate() {
                *keep &= core.iter().any(|m| m.rows[i].iter().any(|&(j, _)| remap[j].is_some()));
            }
            for m in core {
                let mut mask = prev[f].iter();
                m.rows.retain(|_| *mask.next().unwrap());
                for row in &mut m.rows {
                    row.retain_mut(|(j, _)| {
                        if let Some(new) = remap[*j] { *j = new; true } else { false }
                    });
                }
                m.cols = cols;
            }
        }
        self
    }

    /// Merge bit-identical continuations; digit and destination are part of the signature.
    fn merge_equal_continuations(&mut self) {
        for f in (1..CHAIN_FIELDS).rev() {
            let (before, after) = self.0.split_at_mut(f);
            let core = &mut after[0];
            let mut groups = HashMap::new();
            let mut representative = Vec::new();
            let membership: Vec<_> = (0..core[0].rows.len()).map(|i| {
                let signature: Vec<_> = core.iter().enumerate().flat_map(|(digit, m)| {
                    m.rows[i].iter().map(move |&(j, p)| (digit, j, p.to_bits()))
                }).collect();
                let n = groups.len();
                let id = *groups.entry(signature).or_insert(n);
                representative.push(id == n);
                id
            }).collect();
            if groups.len() == membership.len() { continue; }
            for matrix in &mut before[f - 1] {
                matrix.cols = groups.len();
                for row in &mut matrix.rows {
                    let mut reduced = BTreeMap::new();
                    for (j, p) in row.drain(..) { *reduced.entry(membership[j]).or_default() += p; }
                    row.extend(reduced);
                }
            }
            for m in core {
                let mut mask = representative.iter();
                m.rows.retain(|_| *mask.next().unwrap());
            }
        }
    }

    fn value(&self, key: Tuple) -> f64 {
        let mut row = vec![1.0];
        for (core, digit) in self.0.iter().zip(key) {
            let m = &core[digit];
            let mut next = vec![0.0; m.cols];
            for (&a, edges) in row.iter().zip(&m.rows) {
                for &(j, v) in edges { next[j] += a * v; }
            }
            row = next;
        }
        row[0]
    }

    fn strict_prefix(&self) -> Self {
        Self(self.0.iter().enumerate().map(|(f, core)| {
            let first = f == 0;
            let last = f + 1 == CHAIN_FIELDS;
            let (rows, cols) = (core[0].rows.len(), core[0].cols);
            let less = if last { 0 } else { cols };
            let mut prefix = vec![BTreeMap::<usize, f64>::new(); rows];
            let total: Vec<Row> = if first { vec![] } else {
                (0..rows).map(|i| {
                    let mut sum = BTreeMap::new();
                    for m in core {
                        for &(j, v) in &m.rows[i] { *sum.entry(less + j).or_default() += v; }
                    }
                    sum.into_iter().collect()
                }).collect()
            };
            core.iter().map(|equal| {
                let mut out = Vec::with_capacity(rows + total.len());
                for (eq, pre) in equal.rows.iter().zip(&mut prefix) {
                    let mut row = Vec::with_capacity(if last { pre.len() } else { eq.len() + pre.len() });
                    if !last { row.extend_from_slice(eq); }
                    row.extend(pre.iter().map(|(&j, &v)| (less + j, v)));
                    out.push(row);
                    for &(j, v) in eq { *pre.entry(j).or_default() += v; }
                }
                out.extend_from_slice(&total);
                Matrix { rows: out, cols: cols + less }
            }).collect()
        }).collect())
    }

    fn product(&self, other: &Self) -> Self {
        let mut sources = vec![(0, 0)];
        let mut out = Vec::with_capacity(CHAIN_FIELDS);
        for (a, b) in self.0.iter().zip(&other.0) {
            let mut destination_ids = HashMap::new();
            let mut destinations = Vec::new();
            let mut core: Core = a.iter().zip(b).map(|(a, b)| {
                let rows = sources.iter().map(|&(left, right)| {
                    let mut edges = Vec::new();
                    for &(l, x) in &a.rows[left] {
                        for &(r, y) in &b.rows[right] {
                            let p = x * y;
                            if p == 0.0 { continue; }
                            let j = *destination_ids.entry((l, r)).or_insert_with(|| {
                                destinations.push((l, r));
                                destinations.len() - 1
                            });
                            edges.push((j, p));
                        }
                    }
                    edges.sort_unstable_by_key(|&(j, _)| j);
                    edges
                }).collect();
                Matrix { rows, cols: 0 }
            }).collect();
            if destinations.is_empty() {
                return Self::constant(&std::array::from_fn(|f| self.0[f].len()), 0.0);
            }
            for m in &mut core { m.cols = destinations.len(); }
            out.push(core);
            sources = destinations;
        }
        Self(out)
    }

    fn sum(terms: &[(f64, &Self)]) -> Self {
        Self((0..CHAIN_FIELDS).map(|f| {
            let first = f == 0;
            let last = f + 1 == CHAIN_FIELDS;
            (0..terms[0].1.0[f].len()).map(|digit| {
                let mut rows: Vec<Row> = vec![];
                if first { rows.push(vec![]); }
                let mut offset = 0;
                for &(weight, term) in terms {
                    let m = &term.0[f][digit];
                    for row in &m.rows {
                        if first {
                            rows[0].extend(row.iter().filter_map(|&(j, x)| {
                                let p = weight * x;
                                (p != 0.0).then_some((offset + j, p))
                            }));
                        } else {
                            rows.push(row.iter().map(|&(j, x)| (offset + j, x)).collect());
                        }
                    }
                    if !last { offset += m.cols; }
                }
                Matrix { rows, cols: if last { 1 } else { offset } }
            }).collect()
        }).collect())
    }
}

#[derive(Clone, Copy)]
enum Incoming<'a> { State(usize), Initial(&'a [f64]) }

fn transfer(toy: &Toy, sizes: &[usize; CHAIN_FIELDS], slot: usize, input: Incoming<'_>, root: usize) -> Fields {
    let incoming = match input {
        Incoming::State(source) => toy.transfer(slot, source, root),
        Incoming::Initial(initial) => initial[root],
    };
    Fields(sizes.iter().enumerate().map(|(field, &classes)| (0..classes).map(|value| match field {
        0 => Matrix::scalar(if value == 0 { 0.0 } else { incoming * toy.leaf(slot, 0, root, value) }),
        // A start introduces its role's latent state. The end sums out that role,
        // leaving the next role to read the same fixed fact root.
        1 | 3 => Matrix {
            rows: vec![(0..toy.states).filter_map(|start| {
                let mass = toy.transfer(slot, root, start) * toy.leaf(slot, field, start, value);
                (mass != 0.0).then_some((start, mass))
            }).collect()],
            cols: toy.states,
        },
        _ => Matrix {
            rows: (0..toy.states).map(|start| {
                let mass = (0..toy.states).map(|end| {
                    toy.transfer(slot, start, end) * toy.leaf(slot, field, end, value)
                }).sum::<f64>();
                if mass == 0.0 { vec![] } else { vec![(0, mass)] }
            }).collect(),
            cols: 1,
        },
    }).collect()).collect())
}

fn legal_spans(sizes: &[usize; CHAIN_FIELDS]) -> Fields {
    Fields(sizes.iter().enumerate().map(|(f, &n)| (0..n).map(|v| match f {
        1 | 3 => Matrix { rows: vec![vec![(v, 1.0)]], cols: n },
        2 | 4 => Matrix { rows: (0..n).map(|start| if start < v { vec![(0, 1.0)] } else { vec![] }).collect(), cols: 1 },
        _ => Matrix::scalar(1.0),
    }).collect()).collect())
}

#[test]
fn legal_span_sum_moves_shared_transition_after_start_prefix() {
    let starts = [[2, 3], [5, 7], [11, 13], [17, 19]];
    let ends = [[23, 29], [31, 37], [41, 43], [47, 53]];
    let transition = [[59, 61], [67, 71]];
    let mut prefix = [0, 0];
    for (end, leaf) in ends.into_iter().enumerate() {
        for (to, emission) in leaf.into_iter().enumerate() {
            let actual = (prefix[0] * transition[0][to] + prefix[1] * transition[1][to]) * emission;
            let expected: i32 = starts[..end].iter().map(|row| {
                (row[0] * transition[0][to] + row[1] * transition[1][to]) * emission
            }).sum();
            assert_eq!(actual, expected, "end {end}, outgoing state {to}");
        }
        for (sum, start) in prefix.iter_mut().zip(starts[end]) { *sum += start; }
    }
}

/// Sum one positive slot over all legal span pairs without materializing a
/// span matrix. `initial` is the root state distribution entering slot 0.
fn one_slot_positive_mass_by_state(toy: &Toy, initial: &[f64]) -> Vec<f64> {
    let mut row: Vec<_> = initial.iter().enumerate().map(|(state, &mass)| {
        mass * (1..toy.relations()).map(|r| toy.leaf(0, 0, state, r)).sum::<f64>()
    }).collect();
    for start_field in [1, 3] {
        let mut role_at_start = vec![0.0; toy.states];
        let mut prefix_start = vec![0.0; toy.states];
        for point in 0..toy.width() {
            let end_from_start: Vec<f64> = (0..toy.states).map(|z1| {
                (0..toy.states).map(|z2| toy.transfer(0, z1, z2) * toy.leaf(0, start_field + 1, z2, point)).sum()
            }).collect();
            for z1 in 0..toy.states {
                role_at_start[z1] += prefix_start[z1] * end_from_start[z1];
                prefix_start[z1] += toy.leaf(0, start_field, z1, point);
            }
        }
        for root in 0..toy.states {
            let arm: f64 = (0..toy.states).map(|z1| toy.transfer(0, root, z1) * role_at_start[z1]).sum();
            row[root] *= arm;
        }
    }
    row
}

#[test]
fn factored_single_slot_matches_enumerated_legal_positive_mass() {
    let toy = Toy::random(503, 1, 3, 1, 3, 4, false);
    let factored: f64 = one_slot_positive_mass_by_state(&toy, &toy.initial_law()).iter().sum();
    let expected = super::ordered_mass(&toy, &super::ChainEvidence::hidden(1), |t| t, |s| s[0][0] != 0);
    assert!(expected > 0.0 && (factored - expected).abs() < 1e-14);
}

#[test]
fn sparse_prefix_matches_every_lexicographic_cut() {
    // Each endpoint can decide the strict comparison, including the last
    // digit. Illegal query keys still receive the prefix of legal prior keys.
    let sizes = [3; CHAIN_FIELDS];
    let legal = legal_spans(&sizes);
    let prefix = legal.strict_prefix();
    let mut expected = 0.0;
    for code in 0..3usize.pow(CHAIN_FIELDS as u32) {
        let key = std::array::from_fn(|f| code / 3usize.pow((CHAIN_FIELDS - 1 - f) as u32) % 3);
        assert_eq!(prefix.value(key), expected, "{key:?}");
        expected += f64::from(key[1] < key[2] && key[3] < key[4]);
    }
}

#[test]
fn merge_preserves_a_one_bit_continuation_difference() {
    let mut fields = Fields::constant(&[1; CHAIN_FIELDS], 1.0);
    let adjacent = f64::from_bits(1.0f64.to_bits() + 1);
    fields.0[0][0] = Matrix { rows: vec![vec![(0, 2.0), (1, 3.0), (2, 1.0)]], cols: 3 };
    fields.0[1][0].rows = vec![vec![(0, 1.0)], vec![(0, 1.0)], vec![(0, adjacent)]];
    fields.merge_equal_continuations();
    assert_eq!(fields.0[0][0].rows[0], [(0, 5.0), (1, 1.0)]);
    assert_eq!(fields.0[1][0].rows, [vec![(0, 1.0)], vec![(0, adjacent)]]);
}

#[test]
fn full_field_update_matches_explicit_ordered_mass() {
    compare_field_update(None);
    for held in 0..3 { compare_field_update(Some(held)); }
}

fn compare_field_update(held_empty: Option<usize>) {
    let toy = Toy::random(311, 3, 2, 2, 3, 2, false);
    let sizes = [toy.relations(), toy.width(), toy.width(), toy.width(), toy.width()];
    let legal = legal_spans(&sizes);
    let mut none = toy.initial_law();
    let mut messages: Vec<_> = (0..toy.states).map(|_| Fields::constant(&sizes, 0.0)).collect();
    let empty = toy.tuples()[0];
    for slot in 0..toy.slots {
        let prefix: Vec<_> = messages.iter().zip(&none).map(|(old, &none)| {
            Fields::sum(&[(1.0, &old.strict_prefix()), (1.0, &Fields::constant(&sizes, none))])
        }).collect();
        let empty_weight = |from, to| {
            let step = if slot == 0 { if from == to { 1.0 } else { 0.0 } }
                else { toy.transfer(slot, from, to) };
            step * toy.leaf(slot, 0, to, 0)
        };
        messages = (0..toy.states).map(|to| {
            // Before the first slot, the only message is the initial state
            // vector. Absorb it into the relation core rather than creating
            // a separate whole train for every incoming state.
            if slot == 0 {
                return if held_empty == Some(slot) {
                    Fields::constant(&sizes, 0.0)
                } else {
                    transfer(&toy, &sizes, slot, Incoming::Initial(&none), to).product(&legal)
                };
            }
            let new: Vec<_> = (0..toy.states).map(|from| {
                if held_empty == Some(slot) {
                    Fields::constant(&sizes, 0.0)
                } else {
                    prefix[from].product(&transfer(&toy, &sizes, slot, Incoming::State(from), to)).product(&legal)
                }
            }).collect();
            let terms: Vec<_> = (0..toy.states).flat_map(|from| {
                [(empty_weight(from, to), &messages[from]), (1.0, &new[from])]
            }).collect();
            Fields::sum(&terms)
        }).collect();
        none = (0..toy.states).map(|to| (0..toy.states).map(|from| none[from] * empty_weight(from, to)).sum()).collect();
        let widths = |fields: &Fields| -> Vec<_> {
            fields.0.iter().take(CHAIN_FIELDS - 1).map(|core| core[0].cols).collect()
        };
        let before = widths(&messages[0]);
        messages = messages.into_iter().map(|m| m.remove_unreachable(&sizes)).collect();
        let reachable = widths(&messages[0]);
        for m in &mut messages { m.merge_equal_continuations(); }
        eprintln!("slot {}: widths {before:?} -> {reachable:?} -> {:?}", slot + 1, widths(&messages[0]));
        let mut truncated = toy.clone();
        truncated.slots = slot + 1;
        let mut condition = super::ChainEvidence::hidden(truncated.slots);
        if let Some(held) = held_empty.filter(|&held| held <= slot) {
            condition.fields[held][0] = super::FieldEvidence::Values(vec![0]);
        }
        for key in toy.tuples().into_iter().skip(1).chain([empty]) {
            let actual: f64 = if key == empty { none.iter().sum() } else { messages.iter().map(|m| m.value(key)).sum() };
            let expected = super::ordered_mass(&truncated, &condition, |t| t, |s| {
                s.iter().rev().copied().find(|t| t[0] != 0).unwrap_or(empty) == key
            });
            assert!((actual - expected).abs() < 1e-14, "slot {slot}, {key:?}: {actual} vs {expected}");
        }
    }
}
