//! Dense tiny-support reference for field-wise ordered contractions, not a runtime kernel.
use super::{Toy, Tuple, CHAIN_FIELDS};

type Matrix = Vec<Vec<f64>>;
type Core = Vec<Matrix>;

struct Fields(Vec<Core>);

impl Fields {
    fn constant(sizes: &[usize; CHAIN_FIELDS], value: f64) -> Self {
        Self(sizes.iter().enumerate().map(|(f, &n)| {
            vec![vec![vec![if f == 0 { value } else { 1.0 }]]; n]
        }).collect())
    }

    /// Discard links that lie on no nonzero path through the field arrays.
    fn remove_unreachable(&self, sizes: &[usize; CHAIN_FIELDS]) -> Self {
        let mut reachable = vec![vec![true]];
        for core in &self.0 {
            let before = reachable.last().unwrap();
            reachable.push((0..core[0][0].len()).map(|j| {
                core.iter().any(|m| m.iter().enumerate().any(|(i, row)| before[i] && row[j] != 0.0))
            }).collect());
        }
        if !reachable[CHAIN_FIELDS][0] { return Self::constant(sizes, 0.0); }
        let mut kept = vec![vec![0]; CHAIN_FIELDS + 1];
        for f in (0..CHAIN_FIELDS).rev() {
            kept[f] = reachable[f].iter().enumerate().filter_map(|(i, &present)| {
                (present && self.0[f].iter().any(|m| kept[f + 1].iter().any(|&j| m[i][j] != 0.0)))
                    .then_some(i)
            }).collect();
        }
        Self(self.0.iter().enumerate().map(|(f, core)| core.iter().map(|m| {
            kept[f].iter().map(|&i| kept[f + 1].iter().map(|&j| m[i][j]).collect()).collect()
        }).collect()).collect())
    }

    /// Merge exactly equal continuation rows, starting at the last field.
    fn merge_equal_continuations(&mut self) {
        for f in (1..CHAIN_FIELDS).rev() {
            let (before, after) = self.0.split_at_mut(f);
            let core = &mut after[0];
            let mut groups = std::collections::HashMap::new();
            let mut representatives = Vec::new();
            let membership: Vec<_> = (0..core[0].len()).map(|i| {
                let signature: Vec<_> = core.iter().flat_map(|m| m[i].iter().map(|p| p.to_bits())).collect();
                *groups.entry(signature).or_insert_with(|| {
                    representatives.push(i);
                    representatives.len() - 1
                })
            }).collect();
            if representatives.len() == membership.len() { continue; }
            for matrix in &mut before[f - 1] {
                for row in matrix {
                    let mut reduced = vec![0.0; representatives.len()];
                    for (&group, &weight) in membership.iter().zip(row.iter()) { reduced[group] += weight; }
                    *row = reduced;
                }
            }
            for matrix in core {
                *matrix = representatives.iter().map(|&i| matrix[i].clone()).collect();
            }
        }
    }

    fn value(&self, key: Tuple) -> f64 {
        let mut row = vec![1.0];
        for (core, digit) in self.0.iter().zip(key) {
            let matrix = &core[digit];
            let mut next = vec![0.0; matrix[0].len()];
            for (&a, values) in row.iter().zip(matrix) {
                for (b, &v) in next.iter_mut().zip(values) { *b += a * v; }
            }
            row = next;
        }
        row[0]
    }

    fn strict_prefix(&self) -> Self {
        Self(self.0.iter().enumerate().map(|(f, core)| {
            let first = f == 0;
            let last = f + 1 == CHAIN_FIELDS;
            let (rows, cols) = (core[0].len(), core[0][0].len());
            let mut prefix = vec![vec![0.0; cols]; rows];
            let mut total = prefix.clone();
            if !first {
                for matrix in core {
                    for (sum, row) in total.iter_mut().zip(matrix) {
                        for (p, &x) in sum.iter_mut().zip(row) { *p += x; }
                    }
                }
            }
            core.iter().map(|equal| {
                let mut out = vec![vec![0.0; if last { cols } else { 2 * cols }]; if first { rows } else { 2 * rows }];
                for i in 0..rows {
                    for j in 0..cols {
                        if !last { out[i][j] = equal[i][j]; }
                        let less = if last { j } else { cols + j };
                        out[i][less] = prefix[i][j];
                        prefix[i][j] += equal[i][j];
                        if !first { out[rows + i][less] = total[i][j]; }
                    }
                }
                out
            }).collect()
        }).collect())
    }

    fn product(&self, other: &Self) -> Self {
        // Enumerate only destination pairs reached by a shared digit from a
        // reachable source pair. Do not allocate the Cartesian matrix first.
        let mut sources = vec![(0, 0)];
        let mut out = Vec::with_capacity(CHAIN_FIELDS);
        for (a, b) in self.0.iter().zip(&other.0) {
            let mut destination_ids = std::collections::HashMap::new();
            let mut destinations = Vec::new();
            let edges: Vec<Vec<_>> = a.iter().zip(b).map(|(a, b)| {
                let mut edges = Vec::new();
                for (i, &(left, right)) in sources.iter().enumerate() {
                    for (l, &x) in a[left].iter().enumerate().filter(|&(_, x)| *x != 0.0) {
                        for (r, &y) in b[right].iter().enumerate().filter(|&(_, y)| *y != 0.0) {
                            let j = *destination_ids.entry((l, r)).or_insert_with(|| {
                                destinations.push((l, r));
                                destinations.len() - 1
                            });
                            edges.push((i, j, x * y));
                        }
                    }
                }
                edges
            }).collect();
            if destinations.is_empty() {
                let sizes = std::array::from_fn(|f| self.0[f].len());
                return Self::constant(&sizes, 0.0);
            }
            out.push(edges.into_iter().map(|edges| {
                let mut matrix = vec![vec![0.0; destinations.len()]; sources.len()];
                for (i, j, p) in edges { matrix[i][j] = p; }
                matrix
            }).collect());
            sources = destinations;
        }
        Self(out)
    }

    fn sum(terms: &[(f64, &Self)]) -> Self {
        Self((0..CHAIN_FIELDS).map(|f| {
            let first = f == 0;
            let last = f + 1 == CHAIN_FIELDS;
            (0..terms[0].1.0[f].len()).map(|digit| {
                let rows = if first { 1 } else { terms.iter().map(|(_, t)| t.0[f][digit].len()).sum() };
                let cols = if last { 1 } else { terms.iter().map(|(_, t)| t.0[f][digit][0].len()).sum() };
                let mut out = vec![vec![0.0; cols]; rows];
                let (mut r, mut c) = (0, 0);
                for &(weight, term) in terms {
                    let core = &term.0[f][digit];
                    for (i, row) in core.iter().enumerate() {
                        for (j, &x) in row.iter().enumerate() {
                            out[r + i][c + j] += if first { weight * x } else { x };
                        }
                    }
                    if !first { r += core.len(); }
                    if !last { c += core[0].len(); }
                }
                out
            }).collect()
        }).collect())
    }
}

fn transfer(toy: &Toy, sizes: &[usize; CHAIN_FIELDS], slot: usize, from: usize, to: usize) -> Fields {
    Fields(sizes.iter().enumerate().map(|(f, &n)| (0..n).map(|v| {
        let first = f == 0;
        let last = f + 1 == CHAIN_FIELDS;
        (0..if first { 1 } else { toy.states }).map(|i| {
            (0..if last { 1 } else { toy.states }).map(|j| {
                let source = if first { from } else { i };
                let dest = if last { to } else { j };
                let step = if first && slot == 0 { if source == dest { 1.0 } else { 0.0 } }
                    else { toy.transfer(slot, source, dest) };
                if first && v == 0 { 0.0 } else { step * toy.leaf(slot, f, dest, v) }
            }).collect()
        }).collect()
    }).collect()).collect())
}

fn legal_spans(sizes: &[usize; CHAIN_FIELDS]) -> Fields {
    Fields(sizes.iter().enumerate().map(|(f, &n)| (0..n).map(|v| match f {
        1 | 3 => vec![(0..n).map(|start| if start == v { 1.0 } else { 0.0 }).collect()],
        2 | 4 => (0..n).map(|start| vec![if start < v { 1.0 } else { 0.0 }]).collect(),
        _ => vec![vec![1.0]],
    }).collect()).collect())
}

#[test]
fn full_field_update_matches_explicit_ordered_mass() {
    compare_field_update(None);
    compare_field_update(Some(1));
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
            let new: Vec<_> = (0..toy.states).map(|from| {
                if held_empty == Some(slot) {
                    Fields::constant(&sizes, 0.0)
                } else {
                    prefix[from].product(&transfer(&toy, &sizes, slot, from, to)).product(&legal)
                }
            }).collect();
            let terms: Vec<_> = (0..toy.states).flat_map(|from| {
                [(empty_weight(from, to), &messages[from]), (1.0, &new[from])]
            }).collect();
            Fields::sum(&terms)
        }).collect();
        none = (0..toy.states).map(|to| (0..toy.states).map(|from| none[from] * empty_weight(from, to)).sum()).collect();
        let widths = |fields: &Fields| -> Vec<_> {
            fields.0.iter().take(CHAIN_FIELDS - 1).map(|core| core[0][0].len()).collect()
        };
        let before = widths(&messages[0]);
        messages = messages.iter().map(|m| m.remove_unreachable(&sizes)).collect();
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
