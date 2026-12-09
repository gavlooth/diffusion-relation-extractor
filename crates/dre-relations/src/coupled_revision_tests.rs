//! Exhaustive f64 reference for canonical events and frozen revision conditionals.
use burn::prelude::*;
use dre_core::DocumentLayout;

use crate::chain_circuit::endpoints::EndpointLayout;
use crate::chain_circuit::{
    CHAIN_FIELDS, ChainCall, ChainDocument, ChainEvidence, EndpointOrder, FieldEvidence, HeldScope,
    SlotQuery, SlotRoleQuery, TupleSet,
};
use crate::chain_oracle::{Toy, Tuple};
use crate::coupled_revision::{UnitEvent as Event, UnitKind as Unit};
use crate::field_state::FieldReference;
use crate::plan::{SlotPlan, float};
use crate::pointer::{PointerEndpoint, SourcePointerContext, SourcePointerDocument};

const NONE: usize = 4;
const INACTIVE: usize = 5;
const RAW_TO_CANONICAL: [usize; 6] = [0, 1, 1, 2, 3, 4];
const POINTS: [PointerEndpoint; 6] = [
    PointerEndpoint {
        token: 0,
        byte_offset: 0,
    },
    PointerEndpoint {
        token: 0,
        byte_offset: 1,
    },
    PointerEndpoint {
        token: 1,
        byte_offset: 0,
    },
    PointerEndpoint {
        token: 1,
        byte_offset: 1,
    },
    PointerEndpoint {
        token: 2,
        byte_offset: 0,
    },
    PointerEndpoint {
        token: 3,
        byte_offset: 0,
    },
];

fn aliases(value: usize) -> Vec<PointerEndpoint> {
    RAW_TO_CANONICAL[..INACTIVE]
        .iter()
        .zip(&POINTS)
        .filter_map(|(&canonical, &point)| (canonical == value).then_some(point))
        .collect()
}

fn event(slot: usize, unit: Unit, relation: Option<usize>, ends: [Option<usize>; 4]) -> Event {
    Event {
        slot,
        unit,
        fields: std::array::from_fn(|field| {
            if field == 0 {
                relation.map_or(FieldEvidence::Hidden, |r| FieldEvidence::Values(vec![r]))
            } else {
                ends[field - 1].map_or(FieldEvidence::Hidden, |value| {
                    FieldEvidence::EndpointValues(aliases(value))
                })
            }
        }),
    }
}

fn pairs(spans: &[(usize, usize)]) -> Vec<[PointerEndpoint; 2]> {
    spans
        .iter()
        .flat_map(|&(start, end)| {
            let ends = aliases(end);
            aliases(start)
                .into_iter()
                .flat_map(move |a| ends.clone().into_iter().map(move |b| [a, b]))
        })
        .collect()
}

struct Fixture {
    toy: Toy,
}

impl Fixture {
    fn new(slots: usize) -> Self {
        Self {
            toy: Toy::random(162, slots, 2, 2, 2, 3, true),
        }
    }

    fn call(&self, device: &Device, documents: usize) -> (ChainCall, FieldReference) {
        let slots = self.toy.slots;
        let mut call = self.toy.call_repeated(device, documents);
        call.byte_log_probabilities = std::array::from_fn(|field| {
            let row = (0..5)
                .map(|raw| byte_probability(field, raw).ln() as f32)
                .chain([f32::NEG_INFINITY])
                .collect::<Vec<_>>();
            float(
                row.repeat(documents * slots),
                [documents, slots, 3, 2],
                device,
            )
        });
        let tokens = 2 * documents;
        let layout = DocumentLayout::packed(vec![vec![2; documents]], tokens);
        let plan = SlotPlan::queries(&layout, &[vec![slots; documents]]).unwrap();
        let source = (0..documents)
            .map(|document| SourcePointerDocument {
                row: 0,
                document,
                first_token: 2 * document,
                text: if document == 0 { "ab" } else { "xy" },
                token_offsets: &[(0, 1), (1, 2)],
            })
            .collect::<Vec<_>>();
        let context = SourcePointerContext::new(
            &plan,
            Tensor::zeros([1, tokens, 2], device),
            &source,
            Tensor::zeros([2], device),
        )
        .unwrap();
        call.rows = 1;
        call.queries = documents * slots;
        call.documents = (0..documents)
            .map(|document| ChainDocument {
                row: 0,
                source_document: document,
                slots: (document * slots..(document + 1) * slots).collect(),
            })
            .collect();
        call.endpoint_layout = Some(EndpointLayout::new(
            tokens + 1,
            (0..documents).map(|document| (2 * document, 2)).collect(),
        ));
        call.endpoint_order = Some(EndpointOrder::new(
            context.token_offsets.clone(),
            (0..documents)
                .map(|document| (0, 2 * document, 2 * document + 1))
                .collect(),
        ));
        let reference = FieldReference::new(&plan, &context).unwrap();
        assert_eq!(reference.aliases(0, 1), &[POINTS[1], POINTS[2]]);
        (call, reference)
    }

    fn evidence(&self) -> ChainEvidence {
        let mut evidence = ChainEvidence::hidden(self.toy.slots);
        evidence.supplied_endpoint_mentions = Some(pairs(&[(0, 1), (1, 2), (0, 2)]));
        // The rejected subject is legal with several objects. Only one of
        // those facts is absent, so the exact-match intersection must subtract it.
        evidence.absent.push(TupleSet {
            relations: vec![1],
            subjects: pairs(&[(0, 1)]),
            objects: pairs(&[(1, 2)]),
        });
        evidence
    }
}

fn byte_probability(field: usize, raw: usize) -> f64 {
    if raw == NONE {
        return 1.0;
    }
    let first = [[0.35, 0.6], [0.2, 0.7], [0.4, 0.25], [0.8, 0.45]][field][raw / 2];
    if raw % 2 == 0 { first } else { 1.0 - first }
}

fn fields_accept(fields: &[FieldEvidence; CHAIN_FIELDS], tuple: Tuple) -> bool {
    fields
        .iter()
        .enumerate()
        .all(|(field, allowed)| match allowed {
            FieldEvidence::Hidden => true,
            FieldEvidence::Values(values) => values.contains(&if field == 0 {
                tuple[0]
            } else {
                POINTS[tuple[field]].token
            }),
            FieldEvidence::EndpointValues(points) => {
                tuple[0] != 0 && points.contains(&POINTS[tuple[field]])
            }
        })
}

fn allowed(evidence: &ChainEvidence, slot: usize, tuple: Tuple) -> bool {
    if !fields_accept(&evidence.fields[slot], tuple) {
        return false;
    }
    if tuple[0] == 0 {
        // A per-slot pair is a positive observation, even if its set is empty.
        // Document-wide supplied mentions only restrict the positive branch.
        return evidence
            .slot_endpoint_pairs
            .get(slot)
            .is_none_or(|roles| roles.iter().all(Option::is_none));
    }
    let subject = [POINTS[tuple[1]], POINTS[tuple[2]]];
    let object = [POINTS[tuple[3]], POINTS[tuple[4]]];
    if evidence.ordered_endpoints
        && [1, 3].into_iter().any(|start| {
            let a = tuple[start];
            let b = tuple[start + 1];
            a != NONE && b != NONE && RAW_TO_CANONICAL[a] >= RAW_TO_CANONICAL[b]
        })
    {
        return false;
    }
    if evidence
        .supplied_endpoint_mentions
        .as_ref()
        .is_some_and(|pairs| !pairs.contains(&subject) || !pairs.contains(&object))
    {
        return false;
    }
    if let Some(pairs) = evidence.slot_endpoint_pairs.get(slot) {
        if pairs[0]
            .as_ref()
            .is_some_and(|pairs| !pairs.contains(&subject))
            || pairs[1]
                .as_ref()
                .is_some_and(|pairs| !pairs.contains(&object))
        {
            return false;
        }
    }
    evidence
        .absent
        .iter()
        .chain(evidence.slot_absent.get(slot).into_iter().flatten())
        .all(|absent| {
            !absent.relations.contains(&tuple[0])
                || !absent.subjects.contains(&subject)
                || !absent.objects.contains(&object)
        })
}

fn matches(event: &Event, sequence: &[Tuple]) -> bool {
    fields_accept(&event.fields, sequence[event.slot])
}

fn log_add(a: f64, b: f64) -> f64 {
    let high = a.max(b);
    if high == f64::NEG_INFINITY {
        high
    } else {
        high + (a.min(b) - high).exp().ln_1p()
    }
}

struct Oracle {
    rows: Vec<(Vec<Tuple>, f64)>,
}

impl Oracle {
    fn new(toy: &Toy, evidence: &ChainEvidence) -> Self {
        let empty = [0, INACTIVE, INACTIVE, INACTIVE, INACTIVE];
        let tuples = std::iter::once(empty)
            .chain(
                (0..5usize.pow(4))
                    .map(|code| [1, code % 5, code / 5 % 5, code / 25 % 5, code / 125]),
            )
            .collect::<Vec<_>>();
        let mut frontier = vec![Vec::new()];
        for slot in 0..toy.slots {
            let slot_support = tuples
                .iter()
                .copied()
                .filter(|&t| allowed(evidence, slot, t))
                .collect::<Vec<_>>();
            frontier = frontier
                .into_iter()
                .flat_map(|prefix| {
                    slot_support.iter().map(move |&tuple| {
                        let mut sequence = prefix.clone();
                        sequence.push(tuple);
                        sequence
                    })
                })
                .collect();
        }
        let rows = frontier
            .into_iter()
            .map(|sequence| {
                let token_sequence = sequence
                    .iter()
                    .map(|tuple| {
                        std::array::from_fn(|field| {
                            if field == 0 {
                                tuple[0]
                            } else {
                                POINTS[tuple[field]].token
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                let byte_log_weight = sequence
                    .iter()
                    .filter(|t| t[0] != 0)
                    .flat_map(|tuple| {
                        tuple[1..]
                            .iter()
                            .enumerate()
                            .map(|(field, &raw)| byte_probability(field, raw).ln())
                    })
                    .sum::<f64>();
                let log_mass = toy.tree_probability(&token_sequence).ln()
                    + toy.soft_weight(&token_sequence, evidence).ln()
                    + byte_log_weight;
                (sequence, log_mass)
            })
            .collect();
        Self { rows }
    }

    fn log_mass(&self, keep: impl Fn(&[Tuple]) -> bool) -> f64 {
        self.rows
            .iter()
            .filter(|(sequence, _)| keep(sequence))
            .map(|(_, log_mass)| *log_mass)
            .fold(f64::NEG_INFINITY, log_add)
    }

    fn log_probability(&self, keep: impl Fn(&[Tuple]) -> bool) -> f64 {
        self.log_mass(keep) - self.log_mass(|_| true)
    }
}

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor
        .into_data()
        .try_to_vec_as::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect()
}

fn roundoff(expected: f64) -> f64 {
    64.0 * f64::from(f32::EPSILON) * expected.abs().max(1.0)
}

fn close(actual: f64, expected: f64, what: &str) {
    if expected == f64::NEG_INFINITY {
        assert_eq!(actual, expected, "{what} support");
    } else {
        assert!(
            (actual - expected).abs() <= roundoff(expected),
            "{what}: {actual} vs {expected}"
        );
    }
}

#[allow(deprecated)]
fn device() -> Device {
    Device::ndarray()
}

fn canonical_query_fixture() -> (Fixture, ChainEvidence) {
    let fixture = Fixture::new(2);
    let mut evidence = fixture.evidence();
    evidence.ordered_endpoints = true;
    evidence.set_slot_endpoint_pairs(0, 0, pairs(&[(0, 1), (0, 2)]));
    evidence.fields[1][1] = FieldEvidence::EndpointValues(aliases(0));
    evidence.slot_absent = vec![
        vec![],
        vec![TupleSet {
            relations: vec![1],
            subjects: pairs(&[(0, 2)]),
            objects: pairs(&[(0, 2)]),
        }],
    ];
    (fixture, evidence)
}

#[test]
fn canonical_and_physical_alias_marginals_match_fp64_cpu() {
    let (fixture, evidence) = canonical_query_fixture();
    let (call, reference) = fixture.call(&device(), 1);
    let oracle = Oracle::new(&fixture.toy, &evidence);
    let pass = call.condition_pass(std::slice::from_ref(&evidence));
    close(
        host(pass.log_evidence())[0],
        oracle.log_mass(|_| true),
        "conditional partition",
    );
    let law = pass.canonical_marginals(&reference).unwrap();
    let relations = host(law.log_relation);
    for slot in 0..2 {
        let mut total = 0.0;
        for relation in 0..2 {
            let expected = oracle.log_probability(|s| s[slot][0] == relation);
            let actual = relations[slot * 2 + relation];
            close(actual, expected, "relation marginal");
            total += actual.exp();
        }
        close(total, 1.0, "normalized relation marginal");
    }
    let endpoints = law.log_endpoints.map(host);
    let byte_aliases = law.log_aliases.map(host);
    for field in 0..4 {
        for slot in 0..2 {
            let mut total = 0.0;
            for canonical in 0..5 {
                let expected =
                    oracle.log_probability(|s| RAW_TO_CANONICAL[s[slot][field + 1]] == canonical);
                let actual = endpoints[field][slot * 5 + canonical];
                close(actual, expected, "canonical marginal");
                total += actual.exp();
            }
            close(total, 1.0, "normalized endpoint marginal");
            for raw in 0..INACTIVE {
                let expected = oracle.log_probability(|s| s[slot][field + 1] == raw);
                close(
                    byte_aliases[field][slot * 6 + raw],
                    expected,
                    "physical alias marginal",
                );
            }
        }
    }
}

#[test]
fn alone_and_role_union_queries_match_fp64_cpu() {
    let (fixture, evidence) = canonical_query_fixture();
    let (call, _) = fixture.call(&device(), 1);
    let oracle = Oracle::new(&fixture.toy, &evidence);
    let pass = call.condition_pass(std::slice::from_ref(&evidence));
    let allowed_fact = event(
        1,
        Unit::WholeFact,
        Some(1),
        [Some(0), Some(1), Some(0), Some(1)],
    );
    let subject = event(0, Unit::SubjectPair, None, [Some(0), Some(1), None, None]);
    let queries = vec![subject, allowed_fact];
    let answer = pass.alone_log_probabilities(&[queries.clone()]);
    let role_query = SlotRoleQuery {
        slot: 1,
        relation: 1,
        pairs: [pairs(&[(0, 1), (0, 2)]), pairs(&[(0, 1), (1, 2)])],
    };
    let law_query = SlotQuery {
        slot: 1,
        evidence: evidence.fields[1].clone(),
        condition: evidence.fields[1].clone(),
    };
    let gold = call.role_slot_queries(&pass, 0, std::slice::from_ref(&role_query), &[law_query]);
    close(
        gold.log_evidence[0] - gold.log_condition[0],
        oracle.log_probability(|s| {
            let at = s[1];
            at[0] == 1
                && role_query.pairs[0].contains(&[POINTS[at[1]], POINTS[at[2]]])
                && role_query.pairs[1].contains(&[POINTS[at[3]], POINTS[at[4]]])
        }),
        "gold role union",
    );
    for (relation, &probability) in gold.relation[0].iter().enumerate() {
        close(
            probability,
            oracle.log_probability(|s| s[1][0] == relation).exp(),
            "relation diagnostic",
        );
    }
    for (query, &actual) in queries.iter().zip(&answer[0]) {
        close(
            actual,
            oracle.log_probability(|s| matches(query, s)),
            "standalone canonical log score",
        );
    }
    let excluded = event(
        0,
        Unit::WholeFact,
        Some(1),
        [Some(0), Some(1), Some(1), Some(2)],
    );
    let absent_answer = pass.alone_log_probabilities(&[vec![excluded]]);
    assert_eq!(absent_answer[0][0], f64::NEG_INFINITY);
}

#[test]
fn held_scope_uses_other_slot_evidence_and_sums_canonical_aliases_cpu() {
    let (mut fixture, mut condition) = canonical_query_fixture();
    condition.fields[1][1] = FieldEvidence::Hidden;
    let old = event(0, Unit::WholeFact, Some(1), [Some(0), Some(1), None, None]);
    old.apply(&mut condition);
    let whole = HeldScope {
        slot: 0,
        fields: [true, true, true, false, false],
    };
    let subject = HeldScope {
        slot: 0,
        fields: [false, true, true, false, false],
    };
    let scopes = [vec![whole, subject]];

    // The denoiser supplies neutral soft factors on held values. Test that the
    // other fields' soft factors stay in the shared forward and backward calls.
    for field in 0..CHAIN_FIELDS {
        fixture.toy.virtual_values.as_mut().unwrap()[field][0].fill(0.0);
    }
    fixture.toy.virtual_values.as_mut().unwrap()[0][1].fill(0.0);
    let (call, _) = fixture.call(&device(), 1);
    let mut measured = Vec::new();
    for relation in [0, 1] {
        condition.fields[1][0] = FieldEvidence::Values(vec![relation]);
        let actual = call
            .held_scope_log_probabilities(std::slice::from_ref(&condition), &scopes)
            .unwrap();
        for (index, scope) in scopes[0].iter().enumerate() {
            let mut reduced = condition.clone();
            for (field, &mask) in scope.fields.iter().enumerate() {
                if mask {
                    reduced.fields[scope.slot][field] = FieldEvidence::Hidden;
                }
            }
            let oracle = Oracle::new(&fixture.toy, &reduced);
            close(
                actual[0][index],
                oracle.log_probability(|s| matches(&old, s)),
                "held canonical event under another slot's pinned relation",
            );
        }
        measured.push(actual[0][0]);
    }
    assert!(
        (measured[1] - measured[0]).abs() > roundoff(measured[0]),
        "evidence in the other slot should change the same held event's probability"
    );
}

#[test]
fn joint_revision_scores_keep_supplied_pins_and_structural_empty_cpu() {
    let (fixture, mut condition) = canonical_query_fixture();
    condition.fields[1][1] = FieldEvidence::EndpointValues(aliases(0));
    let (call, _) = fixture.call(&device(), 1);
    let pass = call.condition_pass(std::slice::from_ref(&condition));
    let oracle = Oracle::new(&fixture.toy, &condition);
    let empty = event(0, Unit::WholeFact, Some(0), [None; 4]);
    let positive = event(0, Unit::WholeFact, Some(1), [Some(0), Some(1), None, None]);
    let other = event(1, Unit::ObjectPair, None, [None, None, Some(0), Some(1)]);
    let conflicts = event(1, Unit::WholeFact, Some(0), [None; 4]);
    let alternatives = [
        vec![vec![empty.clone(), other.clone()]],
        vec![vec![positive, other.clone()]],
        vec![vec![empty, other]],
        vec![vec![conflicts]],
    ];
    let scores = pass.joint_log_probabilities(&alternatives);
    for (alternative, score) in alternatives.iter().zip(&scores) {
        close(
            score[0],
            oracle.log_probability(|s| alternative[0].iter().all(|e| matches(e, s))),
            "joint event score under the one frozen conditional",
        );
    }
    assert_eq!(scores[0], scores[2], "equal canonical events must tie");
    assert_eq!(
        scores[3][0],
        f64::NEG_INFINITY,
        "EMPTY must respect the other slot's pinned endpoint"
    );
}

#[test]
fn joint_revision_rejects_two_individually_improving_replacements_cpu() {
    let mut toy = Toy::random(162, 2, 2, 2, 2, 1, false);
    toy.initial = vec![0.5, 0.5];
    toy.initial_base = toy.initial.clone();
    // Both roots prefer switching state between slots. Starting in state zero
    // gives P(00)=0.1, with P(01)=0.4, P(10)=0.45, and P(11)=0.05.
    toy.transition = vec![vec![0.2, 0.8], vec![0.9, 0.1]];
    toy.transition_base = toy.transition.clone();
    toy.initial_gates.fill(0.0);
    toy.gates = vec![vec![vec![0.0; 2]; 2]; 2];
    toy.potential[0] = vec![vec![0.0; 2]; 2];
    toy.table[0] = vec![vec![8.0, -8.0], vec![-8.0, 8.0]];

    let call = toy.call(&device());
    let condition = ChainEvidence::hidden(2);
    let pass = call.condition_pass(std::slice::from_ref(&condition));
    let assignments = [[0, 0], [1, 0], [0, 1], [1, 1]];
    let alternatives = assignments.map(|relations| {
        vec![
            relations
                .into_iter()
                .enumerate()
                .map(|(slot, relation)| event(slot, Unit::Relation, Some(relation), [None; 4]))
                .collect(),
        ]
    });
    let scores = pass.joint_log_probabilities(&alternatives);
    let normalizer = toy.tree_log_mass(&condition, &condition);
    for (alternative, score) in alternatives.iter().zip(&scores) {
        let mut evidence = condition.clone();
        for event in &alternative[0] {
            event.apply(&mut evidence);
        }
        close(
            score[0],
            toy.tree_log_mass(&evidence, &condition) - normalizer,
            "joint score under switching state transitions",
        );
    }
    let [old, first, second, joint] = [0, 1, 2, 3].map(|index| scores[index][0]);
    assert!(first > old && second > old && joint < old);
}

/// H170: the log probability of a slot's offered values together, one event per slot on the
/// condition pass with the other slots free, is the exact joint conditional; a slot with one shown
/// field has none.
#[test]
fn offered_values_together_match_the_exact_joint_and_need_two_fields_cpu() {
    let (fixture, evidence) = canonical_query_fixture();
    let (call, _) = fixture.call(&device(), 1);
    let oracle = Oracle::new(&fixture.toy, &evidence);
    let pass = call.condition_pass(std::slice::from_ref(&evidence));
    let pair = event(1, Unit::WholeFact, Some(1), [Some(0), None, Some(0), None]);
    let single = event(0, Unit::Relation, Some(1), [None, None, None, None]);
    let answer = pass.together_log_probabilities(&[vec![(0, single.fields.clone()), (1, pair.fields.clone())]]);
    assert_eq!(answer[0].len(), 2);
    assert!(answer[0][0].is_none(), "one shown field has no joint");
    close(answer[0][1].expect("two shown fields"), oracle.log_probability(|s| matches(&pair, s)), "offered values together");
}

/// The CUDA backing peak since the last call, restarted (`None` without CUDA).
fn restart_cuda_peak() -> Option<u64> {
    #[cfg(feature = "cuda")]
    {
        let peak = burn::cubecl::cuda::cuda_memory_usage().peak_committed_bytes as u64;
        burn::cubecl::cuda::reset_cuda_memory_peaks();
        Some(peak)
    }
    #[cfg(not(feature = "cuda"))]
    None
}

/// H170 test 0 (AGENTS.md "Cost before build"), on a random circuit of the production size (1,024
/// states, 32 gate groups, 638 relations, token width 300) at 11 and 188 documents of 256 slots, every
/// slot with all five fields offered: the per-mark score pass of an extraction call (five marks per
/// slot, `alone_log_probabilities`), the joint event of each slot's offered draw
/// (`together_log_probabilities`, one event per slot) and both in one call's order. One warm-up, then
/// the median of five runs between device synchronizations and the CUDA backing peak of those runs.
#[test]
#[ignore = "CUDA timing; run with DRE_TEST_GPU=1"]
fn keep_joint_cost_gpu() {
    use crate::chain_circuit::ChainUniforms;
    const UNITS: [Unit; CHAIN_FIELDS] = [Unit::Relation, Unit::SubjectStart, Unit::SubjectEnd, Unit::ObjectStart, Unit::ObjectEnd];
    let plain = dre_core::gpu_device();
    let measure = |run: &mut dyn FnMut()| {
        plain.sync().unwrap(); run(); plain.sync().unwrap();
        restart_cuda_peak();
        let mut seconds = (0..5).map(|_| {
            let timer = std::time::Instant::now(); run(); plain.sync().unwrap(); timer.elapsed().as_secs_f64()
        }).collect::<Vec<_>>();
        seconds.sort_by(f64::total_cmp);
        (seconds[2], restart_cuda_peak())
    };
    let slots = 256;
    for documents in [11, 188] {
        let call = Toy::random(7, slots, 1024, 32, 638, 300, true).call_repeated(&plain, documents);
        let pass = call.condition_pass(&vec![ChainEvidence::hidden(slots); documents]);
        let sample = call.sample(&pass, &ChainUniforms::from_seed(3, call.documents()));
        let value = |facts: &[usize; CHAIN_FIELDS], field: usize| FieldEvidence::Values(vec![facts[field]]);
        let marks = sample.documents.iter().map(|draw| (0..slots).flat_map(|slot| (0..CHAIN_FIELDS).map(move |field| (slot, field)))
            .map(|(slot, field)| Event { slot, unit: UNITS[field], fields: std::array::from_fn(|at|
                if at == field { value(&draw.facts[slot], at) } else { FieldEvidence::Hidden }) }).collect::<Vec<_>>()).collect::<Vec<_>>();
        let together = sample.documents.iter().map(|draw| (0..slots)
            .map(|slot| (slot, std::array::from_fn(|field| value(&draw.facts[slot], field)))).collect::<Vec<_>>()).collect::<Vec<_>>();
        let (alone, alone_peak) = measure(&mut || { let _ = pass.alone_log_probabilities(&marks); });
        let (joint, joint_peak) = measure(&mut || { let _ = pass.together_log_probabilities(&together); });
        let (both, both_peak) = measure(&mut || {
            let _ = pass.alone_log_probabilities(&marks);
            let _ = pass.together_log_probabilities(&together);
        });
        println!("KEEP_JOINT_COST {}", serde_json::json!({"documents": documents, "slots_per_document": slots, "marks_per_slot": CHAIN_FIELDS,
            "alone_score_seconds": alone, "alone_score_peak_committed_bytes": alone_peak,
            "joint_seconds": joint, "joint_peak_committed_bytes": joint_peak,
            "alone_and_joint_seconds": both, "alone_and_joint_peak_committed_bytes": both_peak, "timed_runs": 5}));
    }
}
