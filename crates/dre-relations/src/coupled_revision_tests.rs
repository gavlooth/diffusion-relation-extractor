//! Exhaustive FP64 reference for the coupled revision circuit.
use burn::prelude::*;
use dre_core::DocumentLayout;

use crate::chain_circuit::endpoints::EndpointLayout;
use crate::chain_circuit::{
    CHAIN_FIELDS, ChainCall, ChainDocument, ChainEvidence, ChainUniforms, EndpointOrder,
    FieldEvidence, SlotQuery, SlotRoleQuery, TupleSet,
};
use crate::chain_oracle::{Toy, Tuple};
use crate::coupled_revision::{
    RepeatPenalty as Repeat, StrengthPartitions, UnitEvent as Event, UnitKind as Unit, WeightedPass,
};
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

    fn log_mass(&self, repeats: &[Repeat], keep: impl Fn(&[Tuple]) -> bool) -> f64 {
        self.rows
            .iter()
            .filter(|(sequence, _)| keep(sequence))
            .map(|(sequence, log_mass)| {
                log_mass
                    - repeats
                        .iter()
                        .filter(|r| matches(&r.event, sequence))
                        .map(|r| f64::from(r.strength))
                        .sum::<f64>()
            })
            .fold(f64::NEG_INFINITY, log_add)
    }

    fn log_probability(&self, repeats: &[Repeat], keep: impl Fn(&[Tuple]) -> bool) -> f64 {
        self.log_mass(repeats, keep) - self.log_mass(repeats, |_| true)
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

fn weighted_query_fixture() -> (Fixture, ChainEvidence, Vec<Repeat>) {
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
    let old_subject = event(0, Unit::SubjectPair, None, [Some(0), Some(1), None, None]);
    let old_object = event(1, Unit::ObjectPair, None, [None, None, Some(0), Some(2)]);
    let repeats = vec![
        Repeat {
            event: old_subject.clone(),
            strength: 1.25,
        },
        Repeat {
            event: old_object,
            strength: 0.75,
        },
    ];
    (fixture, evidence, repeats)
}

#[test]
fn weighted_canonical_and_physical_alias_marginals_match_fp64_cpu() {
    let (fixture, evidence, repeats) = weighted_query_fixture();
    let (call, reference) = fixture.call(&device(), 1);
    let oracle = Oracle::new(&fixture.toy, &evidence);
    let pass = WeightedPass::new(&call, std::slice::from_ref(&evidence), &[repeats.clone()]);
    close(
        host(pass.log_evidence())[0],
        oracle.log_mass(&repeats, |_| true),
        "weighted partition",
    );
    let law = pass.canonical_marginals(&reference).unwrap();
    let relations = host(law.log_relation);
    for slot in 0..2 {
        let mut total = 0.0;
        for relation in 0..2 {
            let expected = oracle.log_probability(&repeats, |s| s[slot][0] == relation);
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
                let expected = oracle.log_probability(&repeats, |s| {
                    RAW_TO_CANONICAL[s[slot][field + 1]] == canonical
                });
                let actual = endpoints[field][slot * 5 + canonical];
                close(actual, expected, "canonical marginal");
                total += actual.exp();
            }
            close(total, 1.0, "normalized endpoint marginal");
            for raw in 0..INACTIVE {
                let expected = oracle.log_probability(&repeats, |s| s[slot][field + 1] == raw);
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
fn weighted_grouped_and_role_union_queries_match_fp64_cpu() {
    let (fixture, evidence, repeats) = weighted_query_fixture();
    let (call, _) = fixture.call(&device(), 1);
    let oracle = Oracle::new(&fixture.toy, &evidence);
    let pass = WeightedPass::new(&call, std::slice::from_ref(&evidence), &[repeats.clone()]);
    let allowed_fact = event(
        1,
        Unit::WholeFact,
        Some(1),
        [Some(0), Some(1), Some(0), Some(1)],
    );
    let queries = vec![repeats[0].event.clone(), allowed_fact];
    let answer = pass.grouped_alone_and_dependence(&[queries.clone()]);
    let standalone = pass.alone_log_probabilities(&[queries.clone()]);
    assert_eq!(standalone, answer.alone);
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
    let gold = pass.role_slot_queries(0, std::slice::from_ref(&role_query), &[law_query]);
    close(
        gold.log_evidence[0] - gold.log_condition[0],
        oracle.log_probability(&repeats, |s| {
            let at = s[1];
            at[0] == 1
                && role_query.pairs[0].contains(&[POINTS[at[1]], POINTS[at[2]]])
                && role_query.pairs[1].contains(&[POINTS[at[3]], POINTS[at[4]]])
        }),
        "weighted gold role union",
    );
    for (relation, &probability) in gold.relation[0].iter().enumerate() {
        close(
            probability,
            oracle
                .log_probability(&repeats, |s| s[1][0] == relation)
                .exp(),
            "weighted relation diagnostic",
        );
    }
    let joint = oracle.log_probability(&repeats, |s| queries.iter().all(|q| matches(q, s)));
    for (index, query) in queries.iter().enumerate() {
        let alone = oracle.log_probability(&repeats, |s| matches(query, s));
        let other = oracle.log_probability(&repeats, |s| matches(&queries[1 - index], s));
        close(
            answer.alone[0][index],
            alone,
            "standalone canonical log score",
        );
        close(
            answer.dependence[0][index],
            (joint - other - alone).abs(),
            "bundled dependence",
        );
    }
    assert_eq!(answer.unit_passes, 2);
    let excluded = event(
        0,
        Unit::WholeFact,
        Some(1),
        [Some(0), Some(1), Some(1), Some(2)],
    );
    let absent_answer = pass.grouped_alone_and_dependence(&[vec![excluded]]);
    assert_eq!(absent_answer.alone[0][0], f64::NEG_INFINITY);
}

fn strength_at_slot(
    pass: &WeightedPass,
    repeat: &Event,
    gold: &Event,
) -> Option<StrengthPartitions> {
    pass.strength_partitions(&[vec![(repeat.clone(), gold.clone())]])[0][0]
}

#[test]
fn h162_log_weights_preserve_extreme_and_empty_singletons_cpu() {
    let fixture = Fixture::new(1);
    let device = device();
    let (call, _) = fixture.call(&device, 1);
    for old in [
        event(0, Unit::WholeFact, Some(0), [None; 4]),
        event(
            0,
            Unit::WholeFact,
            Some(1),
            [Some(0), Some(1), Some(0), Some(2)],
        ),
    ] {
        let mut evidence = fixture.evidence();
        evidence.fields[0] = old.fields.clone();
        let oracle = Oracle::new(&fixture.toy, &evidence);
        let baseline = WeightedPass::new(&call, std::slice::from_ref(&evidence), &[vec![]]);
        let masses = baseline.repeat_log_masses(&[vec![old.clone()]]);
        close(masses[0][0].event, 0.0, "singleton repeat log probability");
        assert_eq!(masses[0][0].complement, f64::NEG_INFINITY);
        let repeats = vec![Repeat {
            event: old.clone(),
            strength: 900.0,
        }];
        let pass = WeightedPass::new(&call, &[evidence], &[repeats.clone()]);
        close(
            host(pass.log_evidence())[0],
            oracle.log_mass(&repeats, |_| true),
            "finite singleton log mass",
        );
        let answer = strength_at_slot(&pass, &old, &old).unwrap();
        close(
            answer.repeat_log_probability.exp(),
            1.0,
            "singleton repeat probability",
        );
        close(
            answer.repeat_given_gold_log_probability.exp(),
            1.0,
            "singleton gold repeat probability",
        );
        close(answer.single_unit_nll(), 0.0, "singleton NLL");
        close(answer.detached_gradient(), 0.0, "singleton gradient");
        let incompatible = event(
            0,
            Unit::WholeFact,
            Some(if old.fields[0] == FieldEvidence::Values(vec![0]) {
                1
            } else {
                0
            }),
            [None; 4],
        );
        assert!(strength_at_slot(&pass, &old, &incompatible).is_none());
    }
}

#[test]
fn h162_strength_gradient_matches_fp64_and_finite_differences_cpu() {
    let fixture = Fixture::new(2);
    let device = device();
    let (call, _) = fixture.call(&device, 1);
    let mut evidence = fixture.evidence();
    // A surviving supplied start stays pinned while the previous end is penalized.
    evidence.fields[0][1] = FieldEvidence::EndpointValues(aliases(0));
    let oracle = Oracle::new(&fixture.toy, &evidence);
    let old = event(0, Unit::SubjectPair, None, [None, Some(1), None, None]);
    let gold = event(0, Unit::SubjectPair, None, [Some(0), Some(2), None, None]);
    let other = Repeat {
        event: event(1, Unit::WholeFact, Some(0), [None; 4]),
        strength: 0.625,
    };
    let repeats = |strength| {
        vec![
            Repeat {
                event: old.clone(),
                strength,
            },
            other.clone(),
        ]
    };
    let strength = 1.25;
    let original = repeats(strength);
    let oracle_total = oracle.log_mass(&original, |_| true);
    let oracle_gold = oracle.log_mass(&original, |s| matches(&gold, s));
    let oracle_repeat = (oracle.log_mass(&original, |s| matches(&old, s)) - oracle_total).exp();
    let oracle_gold_repeat =
        (oracle.log_mass(&original, |s| matches(&old, s) && matches(&gold, s)) - oracle_gold).exp();
    assert!(oracle_repeat > 0.0 && oracle_repeat < 1.0);
    let oracle_gradient = oracle_gold_repeat - oracle_repeat;
    let measure = |value| {
        let pass = WeightedPass::new(&call, std::slice::from_ref(&evidence), &[repeats(value)]);
        strength_at_slot(&pass, &old, &gold).unwrap()
    };
    let measured = measure(strength);
    close(
        measured.single_unit_nll(),
        oracle_total - oracle_gold,
        "single-unit gold NLL",
    );
    close(
        measured.repeat_log_probability.exp(),
        oracle_repeat,
        "base repeat probability",
    );
    close(
        measured.repeat_given_gold_log_probability.exp(),
        oracle_gold_repeat,
        "gold repeat probability",
    );
    close(
        measured.detached_gradient(),
        oracle_gradient,
        "analytic strength gradient",
    );

    // A symmetric step near the cube root of FP32 epsilon limits cancellation
    // and truncation. Each log-partition third derivative has magnitude <= 1.
    let step = f32::EPSILON.cbrt();
    let lower = measure(strength - step).single_unit_nll();
    let upper = measure(strength + step).single_unit_nll();
    let width = f64::from((strength + step) - (strength - step));
    let finite_difference = (upper - lower) / width;
    let oracle_nll = |value| {
        let repeats = repeats(value);
        oracle.log_mass(&repeats, |_| true) - oracle.log_mass(&repeats, |s| matches(&gold, s))
    };
    let oracle_difference = (oracle_nll(strength + step) - oracle_nll(strength - step)) / width;
    let truncation = f64::from(step).powi(2) / 3.0;
    assert!((oracle_difference - oracle_gradient).abs() <= truncation);
    assert!(
        (finite_difference - measured.detached_gradient()).abs()
            <= truncation
                + (roundoff(lower) + roundoff(upper)) / width
                + roundoff(measured.detached_gradient())
    );

    let conflicting_gold = event(0, Unit::SubjectPair, None, [Some(1), Some(2), None, None]);
    let pass = WeightedPass::new(&call, &[evidence], &[original]);
    assert!(strength_at_slot(&pass, &old, &conflicting_gold).is_none());
}

#[test]
fn h162_sampled_joint_law_and_source_isolation_cpu() {
    let fixture = Fixture::new(2);
    let device = device();
    let (call, reference) = fixture.call(&device, 2);
    let mut first = fixture.evidence();
    first.ordered_endpoints = true;
    first.fields[0][0] = FieldEvidence::Values(vec![1]);
    let mut second = ChainEvidence::hidden(2);
    second.fields[1][0] = FieldEvidence::Values(vec![0]);
    let old = event(0, Unit::SubjectPair, None, [Some(0), Some(1), None, None]);
    let repeats = vec![Repeat {
        event: old.clone(),
        strength: 1.25,
    }];
    let oracle = Oracle::new(&fixture.toy, &first);
    let evidence = [first, second];
    let baseline = WeightedPass::new(&call, &evidence, &[vec![], vec![]]);
    let revised = WeightedPass::new(&call, &evidence, &[repeats.clone(), vec![]]);
    let before = baseline.canonical_marginals(&reference).unwrap();
    let after = revised.canonical_marginals(&reference).unwrap();
    assert_ne!(
        &host(before.log_endpoints[1].clone())[..10],
        &host(after.log_endpoints[1].clone())[..10]
    );
    for (a, b) in before.log_endpoints.into_iter().zip(after.log_endpoints) {
        for (&a, &b) in host(a)[10..].iter().zip(&host(b)[10..]) {
            close(a, b, "other source's canonical law");
        }
    }
    for (&a, &b) in host(before.log_relation)[4..]
        .iter()
        .zip(&host(after.log_relation)[4..])
    {
        close(a, b, "other source's relation law");
    }
    let foreign = event(0, Unit::SubjectPair, None, [Some(0), Some(1), None, None]);
    assert_eq!(
        revised
            .grouped_alone_and_dependence(&[vec![], vec![foreign]])
            .alone[1][0],
        f64::NEG_INFINITY
    );

    let queries = [
        old,
        event(1, Unit::WholeFact, Some(0), [None; 4]),
        event(
            0,
            Unit::WholeFact,
            Some(1),
            [Some(0), Some(1), Some(1), Some(2)],
        ),
    ];
    let mut counts = [0usize; 4];
    let samples = 512;
    let allowed_sequences: std::collections::BTreeSet<_> = oracle
        .rows
        .iter()
        .map(|(sequence, _)| sequence.clone())
        .collect();
    for seed in 0..samples {
        let u = ChainUniforms::from_seed(seed, call.documents());
        let draw = revised.sample_weighted(&u);
        if seed < 8 {
            assert_eq!(
                draw.documents[1],
                baseline.sample_weighted(&u).documents[1],
                "other source's keyed draw"
            );
        }
        let row = &draw.documents[0];
        let sequence = row
            .facts
            .iter()
            .zip(&row.endpoints)
            .map(|(tuple, points)| {
                if tuple[0] == 0 {
                    return [0, INACTIVE, INACTIVE, INACTIVE, INACTIVE];
                }
                std::array::from_fn(|field| {
                    if field == 0 {
                        tuple[0]
                    } else {
                        POINTS
                            .iter()
                            .position(|&point| point == points[field - 1])
                            .unwrap()
                    }
                })
            })
            .collect::<Vec<Tuple>>();
        assert!(
            allowed_sequences.contains(&sequence),
            "draw outside conditioned source support: {sequence:?}"
        );
        for (index, query) in queries.iter().enumerate() {
            counts[index] += usize::from(matches(query, &sequence));
        }
        counts[3] +=
            usize::from(matches(&queries[0], &sequence) && matches(&queries[1], &sequence));
    }
    assert_eq!(counts[2], 0, "excluded tuple never sampled");
    // Simultaneous Hoeffding interval for the four predeclared indicators.
    let tolerance = (f64::ln(2.0 * counts.len() as f64 / 1e-5) / (2.0 * samples as f64)).sqrt();
    for (index, count) in counts.into_iter().enumerate() {
        let expected = oracle
            .log_probability(&repeats, |s| {
                if index < queries.len() {
                    matches(&queries[index], s)
                } else {
                    matches(&queries[0], s) && matches(&queries[1], s)
                }
            })
            .exp();
        let observed = count as f64 / samples as f64;
        assert!(
            (observed - expected).abs() <= tolerance,
            "sample indicator {index}: {observed} vs {expected}"
        );
    }
}

#[test]
fn h162_grouped_pass_count_follows_unit_types_cpu() {
    for slots in [3, 8] {
        let fixture = Fixture::new(slots);
        let device = device();
        let (call, _) = fixture.call(&device, 1);
        let evidence = fixture.evidence();
        let empty = event(0, Unit::WholeFact, Some(0), [None; 4]);
        let pass = WeightedPass::new(
            &call,
            &[evidence],
            &[vec![Repeat {
                event: empty,
                strength: 0.25,
            }]],
        );
        let groups = (0..slots)
            .map(|slot| {
                if slot % 2 == 0 {
                    event(
                        slot,
                        Unit::SubjectPair,
                        None,
                        [Some(0), Some(1), None, None],
                    )
                } else {
                    event(slot, Unit::ObjectPair, None, [None, None, Some(0), Some(2)])
                }
            })
            .collect::<Vec<_>>();
        let result = pass.grouped_alone_and_dependence(&[groups]);
        assert_eq!(result.alone[0].len(), slots);
        assert!(result.alone[0].iter().all(|p| p.is_finite() && *p <= 0.0));
        assert!(
            result.dependence[0]
                .iter()
                .all(|d| d.is_finite() && *d >= 0.0)
        );
        assert_eq!(result.unit_passes, 2);
        assert_eq!((result.forward_sweeps, result.backward_sweeps), (1, 2));
    }
}

fn rare_alternative_fixture() -> (Fixture, ChainEvidence) {
    let mut fixture = Fixture::new(1);
    // The alternate start has about exp(-40) times the unweighted mass of
    // the old start. Subtracting nearly equal FP32 masses loses the alternate.
    fixture.toy.potential[1][0][0] = 0.0;
    fixture.toy.potential[1][0][1] = -40.0;
    let mut evidence = ChainEvidence::hidden(1);
    evidence.fields[0][0] = FieldEvidence::Values(vec![1]);
    evidence.set_slot_endpoint_pairs(0, 0, vec![[POINTS[0], POINTS[3]], [POINTS[2], POINTS[3]]]);
    evidence.set_slot_endpoint_pairs(0, 1, vec![[POINTS[0], POINTS[3]]]);
    (fixture, evidence)
}

#[test]
fn tiny_complement_matches_fp64_cpu() {
    let (fixture, evidence) = rare_alternative_fixture();
    let (call, _) = fixture.call(&device(), 1);
    let oracle = Oracle::new(&fixture.toy, &evidence);
    let old = event(0, Unit::SubjectPair, None, [Some(0), None, None, None]);
    let alternate = event(0, Unit::SubjectPair, None, [Some(1), None, None, None]);
    let repeats = vec![Repeat {
        event: old.clone(),
        strength: 64.0,
    }];
    let pass = WeightedPass::new(&call, &[evidence.clone()], &[repeats.clone()]);
    close(
        host(pass.log_evidence())[0],
        oracle.log_mass(&repeats, |_| true),
        "tiny complement log mass",
    );
    let unweighted = WeightedPass::new(&call, std::slice::from_ref(&evidence), &[vec![]]);
    let masses = unweighted.repeat_log_masses(&[vec![old.clone()]]);
    close(
        masses[0][0].event,
        oracle.log_probability(&[], |s| matches(&old, s)),
        "old event log probability",
    );
    close(
        masses[0][0].complement,
        oracle.log_probability(&[], |s| !matches(&old, s)),
        "tiny complement log probability",
    );
    let old_score = pass.grouped_alone_and_dependence(&[vec![old]]).alone[0][0];
    let alternate_score = pass.grouped_alone_and_dependence(&[vec![alternate]]).alone[0][0];
    assert!(
        old_score.is_finite(),
        "finite penalty preserves the old answer"
    );
    assert!(
        alternate_score.exp() > 0.99,
        "the rare legal alternative dominates after weighting"
    );
}

#[test]
fn absent_repeat_leaves_gold_nll_and_gradient_unchanged_cpu() {
    let (fixture, mut evidence) = rare_alternative_fixture();
    let (call, _) = fixture.call(&device(), 1);
    evidence.absent.push(TupleSet {
        relations: vec![1],
        subjects: vec![[POINTS[0], POINTS[3]]],
        objects: vec![[POINTS[0], POINTS[3]]],
    });
    let banned = event(
        0,
        Unit::WholeFact,
        Some(1),
        [Some(0), Some(2), Some(0), Some(2)],
    );
    let gold = event(
        0,
        Unit::WholeFact,
        Some(1),
        [Some(1), Some(2), Some(0), Some(2)],
    );
    let baseline = WeightedPass::new(&call, &[evidence.clone()], &[vec![]]);
    let revised = WeightedPass::new(
        &call,
        std::slice::from_ref(&evidence),
        &[vec![Repeat {
            event: banned.clone(),
            strength: 900.0,
        }]],
    );
    close(
        host(revised.log_evidence())[0],
        host(baseline.log_evidence())[0],
        "zero-mass repeat",
    );
    let strength = strength_at_slot(&revised, &banned, &gold).unwrap();
    let oracle = Oracle::new(&fixture.toy, &evidence);
    close(
        strength.single_unit_nll(),
        -oracle.log_probability(&[], |s| matches(&gold, s)),
        "gold NLL with an impossible repeat",
    );
    close(
        strength.repeat_log_probability.exp(),
        0.0,
        "absent repeat support",
    );
    close(
        strength.repeat_given_gold_log_probability.exp(),
        0.0,
        "absent repeat inside gold",
    );
    close(strength.detached_gradient(), 0.0, "absent repeat gradient");
}

#[test]
fn batched_strength_targets_keep_other_slots_in_the_weighted_context_cpu() {
    let fixture = Fixture::new(2);
    let (call, _) = fixture.call(&device(), 1);
    let evidence = fixture.evidence();
    let oracle = Oracle::new(&fixture.toy, &evidence);
    let targets = vec![
        (
            event(0, Unit::SubjectPair, None, [Some(0), Some(1), None, None]),
            event(0, Unit::SubjectPair, None, [Some(0), Some(2), None, None]),
        ),
        (
            event(1, Unit::WholeFact, Some(0), [None; 4]),
            event(1, Unit::WholeFact, Some(1), [None; 4]),
        ),
    ];
    let repeats = vec![
        Repeat {
            event: targets[0].0.clone(),
            strength: 1.25,
        },
        Repeat {
            event: targets[1].0.clone(),
            strength: 0.625,
        },
    ];
    let pass = WeightedPass::new(&call, &[evidence], &[repeats.clone()]);
    let answers = pass.strength_partitions(std::slice::from_ref(&targets));
    for ((repeat, gold), answer) in targets.iter().zip(&answers[0]) {
        let answer = answer.unwrap();
        let base_log_prob = oracle.log_probability(&repeats, |s| matches(repeat, s));
        let gold_log_prob = oracle.log_probability(&repeats, |s| matches(gold, s));
        let joint_log_prob =
            oracle.log_probability(&repeats, |s| matches(repeat, s) && matches(gold, s));
        close(
            answer.detached_gradient(),
            (joint_log_prob - gold_log_prob).exp() - base_log_prob.exp(),
            "slot-local gradient in weighted context",
        );
        close(
            answer.single_unit_nll(),
            -gold_log_prob,
            "slot-local gold NLL in weighted context",
        );
    }
}
