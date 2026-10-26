use dre_relations::factor_constraints::*;
fn facts(id:&str,kind:&str,provenance:TypeProvenance)->EntityFacts {
    EntityFacts{id:id.into(),canonical_id:None,types:vec![kind.into()],provenance,types_complete:true}
}
fn spec()->OntologyConstraints {
    OntologyConstraints::from_json(r#"{"version":1,"namespace":"toy","rules":[
      {"id":"direction","hard":true,"source":"test ontology","exceptions":["exception"],"kind":"antisymmetric","label":"toy:a"},
      {"id":"functional","hard":true,"source":"test ontology","exceptions":[],"kind":"cardinality","label":"toy:a","anchor":"subject","maximum":1},
      {"id":"type","hard":true,"source":"test ontology","exceptions":["exception"],"kind":"type_domain_range","label":"toy:a","domain":["person"],"range":["person"]},
      {"id":"exclude","hard":true,"source":"test ontology","exceptions":[],"kind":"mutual_exclusion","labels":["toy:a","toy:b"],"scope":"subject"}
    ]}"#).unwrap()
}
fn labels()->Vec<String>{vec!["NO_RELATION".into(),"toy:a".into(),"toy:b".into()]}
#[test]
fn constraints_hard_rules_hold_and_exact_matches_independent_exhaustive_oracle() {
    let solver=spec().compile(&labels(),0).unwrap();
    let entities=vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Provided),facts("c","person",TypeProvenance::Gold)];
    let slots:Vec<_>=(0..3).flat_map(|s|(0..3).filter(move |&o|o!=s).map(move |o|ConstraintSlot{subject:s,object:o})).collect();
    for seed in 0..20 {
        let scores:Vec<Vec<f64>>=(0..6).map(|i|(0..3).map(|r|(((i*13+r*7+seed*3) as f64)*0.79).sin()).collect()).collect();
        let result=solver.solve(&slots,&entities,&scores,SolverLimits::default()).unwrap();
        assert!(!result.report.fallback);
        let valid=|assignment:&[usize]| {
            for i in 0..6 {for j in i+1..6 {
                if assignment[i]==1 && assignment[j]==1 {
                    if slots[i].subject==slots[j].object && slots[i].object==slots[j].subject{return false;}
                    if slots[i].subject==slots[j].subject && slots[i].object!=slots[j].object{return false;}
                }
                if slots[i].subject==slots[j].subject && assignment[i]!=0 && assignment[j]!=0 && assignment[i]!=assignment[j]{return false;}
            }} true
        };
        assert!(valid(&result.labels));
        let mut best=f64::NEG_INFINITY;
        for mut code in 0..729 {
            let mut assignment=vec![0;6];for r in &mut assignment{*r=code%3;code/=3;}
            if valid(&assignment){best=best.max((0..6).map(|i|scores[i][assignment[i]]).sum());}
        }
        let actual:f64=(0..6).map(|i|scores[i][result.labels[i]]).sum();
        assert!((actual-best).abs()<1e-12,"MAP {actual} != {best}");
    }
}
#[test]
fn constraints_exceptions_uncertain_and_incomplete_types_are_not_excluded() {
    let solver=spec().compile(&labels(),0).unwrap();
    let slot=[ConstraintSlot{subject:0,object:1}];
    let mut entities=vec![facts("a","place",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold)];
    assert!(!solver.allowed_labels(&slot,&entities)[0][1]);
    entities[0].provenance=TypeProvenance::Predicted;
    assert!(solver.allowed_labels(&slot,&entities)[0][1]);
    entities[0].provenance=TypeProvenance::Provided;entities[0].types_complete=false;
    assert!(solver.allowed_labels(&slot,&entities)[0][1]);
    entities[0].types_complete=true;entities[0].id="exception".into();
    assert!(solver.allowed_labels(&slot,&entities)[0][1]);
    entities[0].types=vec!["person".into()];
    let reverse=[ConstraintSlot{subject:0,object:1},ConstraintSlot{subject:1,object:0}];
    let result=solver.solve(&reverse,&entities,&[vec![0.0,9.0,0.0],vec![0.0,9.0,0.0]],SolverLimits::default()).unwrap();
    assert_eq!(result.labels,vec![1,1],"declared antisymmetry exception survives");
}
#[test]
fn constraints_fallback_and_infeasibility_status_are_serializable() {
    let solver=spec().compile(&labels(),0).unwrap();
    let entities=vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold)];
    let slots=[ConstraintSlot{subject:0,object:1},ConstraintSlot{subject:1,object:0}];
    let result=solver.solve(&slots,&entities,&[vec![0.0,9.0,0.0],vec![0.0,9.0,0.0]],SolverLimits{max_component_slots:1,max_assignments:1,..SolverLimits::default()}).unwrap();
    assert!(result.report.fallback);
    let json=serde_json::to_value(&result.report).unwrap();
    assert_eq!(json["fallback"],true);assert_eq!(json["components"][0]["status"],"fallback_size_limit");
    assert_eq!(result.labels,vec![1,1],"fallback is Level 1, not a falsely exact projection");
    let infeasible=solver.solve(&slots[..1],&entities,&[vec![f64::NEG_INFINITY;3]],SolverLimits::default()).unwrap();
    assert!(infeasible.report.fallback);assert_eq!(infeasible.report.components[0].status,ComponentStatus::NoFeasibleAssignment);
}
#[test]
fn constraints_candidates_use_training_only_and_do_not_activate() {
    let entities=vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold)];
    let mut derivation=TrainingRuleDeriver::default();
    let relation=vec![(0,1,"toy:a".into())];
    assert!(derivation.observe("test",true,&entities,&relation).is_err());
    derivation.observe("train",false,&entities,&relation).unwrap();
    let threshold=DerivationThresholds{min_support:1,min_opportunities:1};
    let candidates=derivation.candidates(threshold);
    assert_eq!(candidates.len(),1,"incomplete graphs give only observed type candidates");
    assert!(candidates.iter().all(|c| !c.active));
    derivation.observe("train",true,&entities,&relation).unwrap();
    assert_eq!(derivation.candidates(threshold).len(),3);
    derivation.observe("train",true,&entities,&[(0,1,"toy:a".into()),(1,0,"toy:a".into())]).unwrap();
    assert!(!derivation.candidates(threshold).iter().any(|c|matches!(c.rule,Rule::Antisymmetric{..})));
}

#[test]
fn constraints_local_types_do_not_create_artificial_dense_fallback() {
    let mut spec=spec();spec.rules.retain(|r|matches!(r.rule,Rule::TypeDomainRange{..}));
    let solver=spec.compile(&labels(),0).unwrap();
    let entities=vec![facts("a","place",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),facts("c","person",TypeProvenance::Gold)];
    let slots=[ConstraintSlot{subject:0,object:1},ConstraintSlot{subject:0,object:2}];
    let solution=solver.solve(&slots,&entities,&[vec![0.0,10.0,-1.0],vec![0.0,10.0,-1.0]],SolverLimits{max_component_slots:1,max_assignments:3,..SolverLimits::default()}).unwrap();
    assert!(!solution.report.fallback);assert_eq!(solution.labels,vec![0,0]);assert_eq!(solution.report.components.len(),2);
}

#[test]
fn constraints_multilabel_cooccurrence_prevents_exclusion_candidate() {
    let entities=vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold)];
    let mut derivation=TrainingRuleDeriver::default();
    let threshold=DerivationThresholds{min_support:1,min_opportunities:1};
    derivation.observe("train",true,&entities,&[(0,1,"toy:a".into())]).unwrap();
    derivation.observe("train",true,&entities,&[(0,1,"toy:b".into())]).unwrap();
    assert!(derivation.candidates(threshold).iter().any(|c|matches!(c.rule,Rule::MutualExclusion{..})));
    derivation.observe("train",true,&entities,&[(0,1,"toy:a".into()),(0,1,"toy:b".into())]).unwrap();
    assert!(!derivation.candidates(threshold).iter().any(|c|matches!(c.rule,Rule::MutualExclusion{..})));
}

#[test]
fn constraints_canonical_aliases_are_one_value_and_keep_declared_exceptions() {
    let solver=spec().compile(&labels(),0).unwrap();
    let mut entities=vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),facts("b_alias","person",TypeProvenance::Gold)];
    entities[1].canonical_id=Some("Q2".into());entities[2].canonical_id=Some("Q2".into());
    let slots=[ConstraintSlot{subject:0,object:1},ConstraintSlot{subject:0,object:2}];
    let solution=solver.solve(&slots,&entities,&[vec![0.0,9.0,0.0],vec![0.0,9.0,0.0]],SolverLimits::default()).unwrap();
    assert_eq!(solution.labels,vec![1,1],"two mentions of one canonical value do not violate functionality");
    entities[0].types=vec!["place".into()];entities[0].canonical_id=Some("exception".into());
    assert!(solver.allowed_labels(&slots,&entities).iter().all(|row|row[1]));
}

#[test]
fn constraints_total_work_budget_is_deterministic_and_visible() {
    let mut spec = spec(); spec.rules.clear();
    let solver = spec.compile(&labels(), 0).unwrap();
    let entities = vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold)];
    let slots = vec![ConstraintSlot { subject: 0, object: 1 }; 5];
    let result = solver.solve(&slots, &entities, &vec![vec![0.0,1.0,2.0]; 5],
        SolverLimits { max_total_assignments: 7, ..SolverLimits::default() }).unwrap();
    assert_eq!(result.report.components.iter().map(|c| c.assignments).sum::<usize>(), 6);
    assert_eq!(result.report.components.iter().map(|c| &c.status).collect::<Vec<_>>(),
        vec![&ComponentStatus::Exact,&ComponentStatus::Exact,&ComponentStatus::FallbackSizeLimit,
             &ComponentStatus::FallbackSizeLimit,&ComponentStatus::FallbackSizeLimit]);
    assert!(result.report.fallback);
    assert_eq!(result.labels, vec![2; 5]);
}

#[test]
fn constraints_soft_cache_remaps_offsets_and_invalidates_facts_and_declarations() {
    let mut spec = spec();
    spec.rules.retain(|r| matches!(r.rule, Rule::Cardinality { .. } | Rule::TypeDomainRange { .. }));
    for rule in &mut spec.rules { rule.hard = false; }
    let mut entities = vec![facts("a","place",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),
        facts("c","person",TypeProvenance::Gold)];
    let slots = [ConstraintSlot { subject: 0, object: 1 }, ConstraintSlot { subject: 0, object: 2 }];
    let factors = spec.soft_factors(&slots,&entities,&labels(),0,&[0,1],0).unwrap();
    assert_eq!(factors.len(), 3);
    assert_eq!(spec.discrete_features(&slots,&entities,&labels(),0,&[1,1]).unwrap(),[2,0,0,1]);
    let remapped = spec.soft_factors(&slots,&entities,&labels(),0,&[7,2],9).unwrap();
    for (old, new) in factors.iter().zip(&remapped) {
        let map = |v: usize| [7,2][v/3]*3+v%3;
        assert_eq!(new.document, 9); assert_eq!(new.feature, old.feature);
        assert_eq!(new.left,map(old.left)); assert_eq!(new.right,old.right.map(map));
    }
    entities[2].canonical_id = Some("b".into());
    assert_eq!(spec.soft_factors(&slots,&entities,&labels(),0,&[0,1],0).unwrap().len(),2);
    entities[0].types_complete = false;
    assert!(spec.soft_factors(&slots,&entities,&labels(),0,&[0,1],0).unwrap().is_empty());
    entities[2].canonical_id = None;
    spec.rules.retain(|r| matches!(r.rule, Rule::TypeDomainRange { .. }));
    assert!(spec.soft_factors(&slots,&entities,&labels(),0,&[0,1],0).unwrap().is_empty());
}

#[test]
fn indexed_soft_factors_match_independent_quadratic_oracle_for_every_scope() {
    let mut entities = vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),
        facts("b_alias","person",TypeProvenance::Gold),facts("except","person",TypeProvenance::Gold)];
    entities[2].canonical_id = Some("b".into());
    let slots: Vec<_> = (0..4).flat_map(|s| (0..4).filter(move |&o| o != s)
        .map(move |o| ConstraintSlot { subject: s, object: o })).collect();
    let flats: Vec<_> = (0..slots.len()).map(|i| i*2+1).collect();
    let mut rules = vec![Rule::Antisymmetric { label: "toy:a".into() }];
    for anchor in [Anchor::Subject, Anchor::Object] {
        rules.push(Rule::Cardinality { label: "toy:a".into(), anchor, maximum: 1 });
    }
    for scope in [Scope::DirectedPair, Scope::UnorderedPair, Scope::Subject, Scope::Object] {
        rules.push(Rule::MutualExclusion { labels: labels()[1..].to_vec(), scope });
    }
    let identity = |i: usize| entities[i].canonical_id.as_deref().unwrap_or(&entities[i].id);
    for rule in rules {
        for exceptions in [vec![], vec!["except".to_string()]] {
            let spec = OntologyConstraints { version: 1, namespace: "toy".into(), notes: vec![], candidates: vec![],
                rules: vec![ConstraintRule { id: "oracle".into(), hard: false, source: "test".into(),
                    exceptions: exceptions.clone(), rule: rule.clone() }] };
            let factors = spec.soft_factors(&slots,&entities,&labels(),0,&flats,7).unwrap();
            let mut expected = Vec::new();
            for i in 0..slots.len() { for j in i+1..slots.len() {
                let (s,o,t,u) = (identity(slots[i].subject),identity(slots[i].object),
                    identity(slots[j].subject),identity(slots[j].object));
                if exceptions.iter().any(|e| [s,o,t,u].contains(&e.as_str())) { continue; }
                let feature = match rule {
                    Rule::Antisymmetric { .. } => (s == u && o == t).then_some(1),
                    Rule::Cardinality { anchor, .. } => {
                        (if anchor == Anchor::Subject { s == t && o != u } else { o == u && s != t }).then_some(3)
                    },
                    Rule::MutualExclusion { scope, .. } => (match scope {
                        Scope::DirectedPair => s == t && o == u,
                        Scope::UnorderedPair => (s == t && o == u) || (s == u && o == t),
                        Scope::Subject => s == t, Scope::Object => o == u,
                    }).then_some(2),
                    _ => unreachable!(),
                };
                if let Some(feature) = feature {
                    if feature == 2 {
                        expected.push((7,flats[i]*3+1,Some(flats[j]*3+2),2));
                        expected.push((7,flats[i]*3+2,Some(flats[j]*3+1),2));
                    } else { expected.push((7,flats[i]*3+1,Some(flats[j]*3+1),feature)); }
                }
            }}
            assert_eq!(factors.iter().map(|f| (f.document,f.left,f.right,f.feature)).collect::<Vec<_>>(), expected);
            for seed in 0..30 {
                let selected: Vec<_> = (0..slots.len()).map(|i| (i*7+seed)%3).collect();
                let mut counts = [0u64;4];
                let active = |v: usize| selected[(v/3-1)/2] == v%3;
                for f in &factors {
                    if active(f.left) && f.right.is_none_or(active) { counts[f.feature] += 1; }
                }
                assert_eq!(spec.discrete_features(&slots,&entities,&labels(),0,&selected).unwrap(),counts);
            }
        }
    }
}

#[test]
fn discrete_features_count_collapsed_pointer_pairs_without_quadratic_expansion() {
    let mut spec = spec();
    spec.rules.retain(|r| matches!(r.rule,Rule::MutualExclusion { .. }));
    spec.rules[0].hard = false;
    let entities = vec![facts("a","person",TypeProvenance::Unknown),facts("b","person",TypeProvenance::Unknown)];
    let slots = vec![ConstraintSlot { subject:0,object:1 };4096];
    let selected: Vec<_> = (0..slots.len()).map(|i|1+i%2).collect();
    assert_eq!(spec.discrete_features(&slots,&entities,&labels(),0,&selected).unwrap(),[0,0,2048*2048,0]);
    if let Rule::MutualExclusion { labels, .. } = &mut spec.rules[0].rule {
        *labels = vec!["toy:a".into(),"toy:a".into(),"toy:b".into()];
    }
    assert_eq!(spec.discrete_features(&slots,&entities,&labels(),0,&selected).unwrap(),[0,0,2*2048*2048,0]);
}

fn functional_spec() -> OntologyConstraints {
    let mut definition = spec();
    definition.rules.retain(|rule| matches!(rule.rule, Rule::Cardinality { .. }));
    definition
}

#[test]
fn exp004_project_facts_ignores_nr_scores_and_keeps_underflowed_positives_and_self_groups() {
    let mut definition = spec();
    definition.rules.clear();
    let solver = definition.compile(&labels(), 0).unwrap();
    let entities = vec![facts("a","person",TypeProvenance::Unknown),
        facts("b","person",TypeProvenance::Unknown),facts("c","person",TypeProvenance::Unknown)];
    let slots = [ConstraintSlot { subject:0,object:1 },ConstraintSlot { subject:0,object:2 }];
    let result = solver.project_facts(&slots,&entities,&[7,7,9],
        &[vec![1e300,-10.0,-20.0],vec![f64::NAN,f64::NEG_INFINITY,f64::NEG_INFINITY]],
        &[0.7,0.0],None,&vec![&[0,1,2][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(result.solution.labels,vec![1,1]);
    assert!(result.repaired.is_empty());
    assert!(!result.solution.report.fallback);
    assert!(solver.validate_assignments(&slots,&entities,&[7,7,9],&result.solution.labels).unwrap());
    let allowed = solver.allowed_positive_labels(&slots,&entities).unwrap();
    assert_eq!(allowed,vec![vec![false,true,true];2]);
}

#[test]
fn exp004_project_facts_hard_conflicts_use_fact_probability_before_relation_score() {
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let solver = functional_spec().compile(&labels,0).unwrap();
    let entities = vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),
        facts("c","person",TypeProvenance::Gold)];
    let slots = [ConstraintSlot { subject:0,object:1 },ConstraintSlot { subject:0,object:2 }];
    let scores = [vec![1e6,-1000.0],vec![1e9,1000.0]];
    let result = solver.project_facts(&slots,&entities,&[0,1,2],&scores,&[0.9,0.8],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(result.solution.labels,vec![1,0]);
    assert_eq!(result.repaired,vec![1]);
    assert!(result.limited_search_conflicts.is_empty());
    let tied = solver.project_facts(&slots,&entities,&[0,1,2],
        &[vec![0.0,1.0],vec![0.0,1.0]],&[0.8,0.8],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(tied.solution.labels,vec![1,0],"equal objectives keep the earlier source fact");
}

#[test]
fn exp004_project_facts_relabels_positive_alternatives_before_any_hard_repair() {
    let solver = functional_spec().compile(&labels(),0).unwrap();
    let entities = vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),
        facts("c","person",TypeProvenance::Gold)];
    let slots = [ConstraintSlot { subject:0,object:1 },ConstraintSlot { subject:0,object:2 }];
    let result = solver.project_facts(&slots,&entities,&[0,1,2],
        &[vec![1e30,3.0,1.0],vec![1e30,4.0,1.0]],&[0.9,0.8],None,&vec![&[0,1,2][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(result.solution.labels,vec![2,1]);
    assert!(result.repaired.is_empty());
    assert!(solver.validate_assignments(&slots,&entities,&[0,1,2],&result.solution.labels).unwrap());
}

#[test]
fn exp004_project_facts_rechecks_final_group_cardinality_and_preserves_native_exceptions() {
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let mut definition = functional_spec();
    let mut entities = (0..4).map(|i|facts(&format!("e{i}"),"person",TypeProvenance::Gold)).collect::<Vec<_>>();
    for (i,entity) in entities.iter_mut().enumerate() { entity.canonical_id=Some(format!("Q{i}")); }
    let slots = [ConstraintSlot { subject:0,object:2 },ConstraintSlot { subject:1,object:3 }];
    let scores = [vec![0.0,1.0],vec![0.0,2.0]];
    let solver = definition.compile(&labels,0).unwrap();
    assert!(solver.validate_assignments(&slots,&entities,&[0,1,2,3],&[1,1]).unwrap());
    assert!(!solver.validate_assignments(&slots,&entities,&[7,7,8,9],&[1,1]).unwrap());
    let grouped = solver.project_facts(&slots,&entities,&[7,7,8,9],&scores,&[0.9,0.8],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(grouped.solution.labels,vec![1,0],"learned groups override native IDs for structural factors");
    let aliases = solver.project_facts(&slots,&entities,&[7,7,8,8],&scores,&[0.9,0.8],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(aliases.solution.labels,vec![1,1],"one final target group is one distinct value");
    definition.rules[0].exceptions=vec!["Q0".into()];
    let excepted = definition.compile(&labels,0).unwrap().project_facts(&slots,&entities,&[7,7,8,9],
        &scores,&[0.9,0.8],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(excepted.solution.labels,vec![1,1],"trusted source exceptions survive learned identities");
}

#[test]
fn exp004_project_facts_hard_types_do_not_use_predicted_types() {
    let mut definition = spec();
    definition.rules.retain(|rule| matches!(rule.rule,Rule::TypeDomainRange { .. }));
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let solver = definition.compile(&labels,0).unwrap();
    let mut entities = vec![facts("a","place",TypeProvenance::Gold),facts("b","person",TypeProvenance::Provided)];
    let slots = [ConstraintSlot { subject:0,object:1 }];
    let scores = [vec![f64::NEG_INFINITY,100.0]];
    let hard = solver.project_facts(&slots,&entities,&[3,4],&scores,&[0.99],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(hard.solution.labels,vec![0]);assert_eq!(hard.repaired,vec![0]);
    assert!(!solver.validate_assignments(&slots,&entities,&[3,4],&[1]).unwrap());
    entities[0].provenance=TypeProvenance::Predicted;
    let uncertain = solver.project_facts(&slots,&entities,&[3,4],&scores,&[0.99],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(uncertain.solution.labels,vec![1]);
    entities[0].provenance=TypeProvenance::Gold;
    entities[0].canonical_id=Some("exception".into());
    let excepted = solver.project_facts(&slots,&entities,&[3,4],&scores,&[0.99],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(excepted.solution.labels,vec![1]);
}

#[test]
fn exp004_project_facts_limited_search_is_hard_valid_and_reports_local_conflicts() {
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let solver = functional_spec().compile(&labels,0).unwrap();
    let entities = (0..4).map(|i|facts(&format!("e{i}"),"person",TypeProvenance::Gold)).collect::<Vec<_>>();
    let slots = [ConstraintSlot { subject:0,object:1 },ConstraintSlot { subject:0,object:2 },
        ConstraintSlot { subject:0,object:3 }];
    let result = solver.project_facts(&slots,&entities,&[0,1,2,3],
        &[vec![1e30,1000.0],vec![1e30,-1000.0],vec![1e30,500.0]],&[0.6,0.9,0.8],
        None,&vec![&[0,1][..];slots.len()],SolverLimits { max_component_slots:1,..SolverLimits::default() }).unwrap();
    assert_eq!(result.solution.labels,vec![0,1,0]);
    assert_eq!(result.repaired,vec![0,2]);
    assert_eq!(result.limited_search_conflicts,vec![0,2]);
    assert!(result.solution.report.fallback);
    assert_eq!(result.solution.report.components[0].status,ComponentStatus::FallbackSizeLimit);
    assert!(solver.validate_assignments(&slots,&entities,&[0,1,2,3],&result.solution.labels).unwrap());
    let json = serde_json::to_value(&result.solution.report).unwrap();
    assert_eq!(json["fallback"],true);
    assert_eq!(json["components"][0]["status"],"fallback_size_limit");
}

#[test]
fn exp004_project_facts_limited_search_tries_every_allowed_positive_extension() {
    let solver = functional_spec().compile(&labels(),0).unwrap();
    let entities = vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),
        facts("c","person",TypeProvenance::Gold)];
    let slots = [ConstraintSlot { subject:0,object:1 },ConstraintSlot { subject:0,object:2 }];
    let result = solver.project_facts(&slots,&entities,&[0,1,2],&[vec![1e20,3.0,1.0],vec![1e20,4.0,1.0]],
        &[0.9,0.8],None,&vec![&[0,1,2][..];slots.len()],SolverLimits { max_total_assignments:0,..SolverLimits::default() }).unwrap();
    assert_eq!(result.solution.labels,vec![1,2]);
    assert!(result.repaired.is_empty());assert!(result.limited_search_conflicts.is_empty());
    assert!(result.solution.report.fallback);
    assert!(solver.validate_assignments(&slots,&entities,&[0,1,2],&result.solution.labels).unwrap());
}

#[test]
fn exp004_project_facts_exact_objective_matches_independent_exhaustive_reference() {
    let solver = spec().compile(&labels(),0).unwrap();
    let entities = (0..3).map(|i|facts(&format!("e{i}"),"person",TypeProvenance::Gold)).collect::<Vec<_>>();
    let slots = (0..3).flat_map(|s|(0..3).filter(move |&o|o!=s)
        .map(move |o|ConstraintSlot { subject:s,object:o })).collect::<Vec<_>>();
    let probabilities = [0.5,0.625,0.75,0.875,1.0,0.5];
    let valid = |selected:&[usize]| {
        for i in 0..slots.len() { for j in i+1..slots.len() {
            if selected[i]==1&&selected[j]==1 {
                if slots[i].subject==slots[j].object&&slots[i].object==slots[j].subject { return false; }
                if slots[i].subject==slots[j].subject&&slots[i].object!=slots[j].object { return false; }
            }
            if slots[i].subject==slots[j].subject&&selected[i]!=0&&selected[j]!=0&&selected[i]!=selected[j] { return false; }
        }}
        true
    };
    for seed in 0..10 {
        let scores = (0..slots.len()).map(|i|vec![1e20,
            ((i*13+seed*3) as f64*0.79).sin(),((i*7+seed*5) as f64*0.43).cos()]).collect::<Vec<_>>();
        let objective = |selected:&[usize]| {
            let retained = selected.iter().enumerate().filter(|&(_,r)|*r!=0).map(|(i,_)|probabilities[i]).sum::<f64>();
            let count = selected.iter().filter(|&&r|r!=0).count();
            let score = selected.iter().enumerate().filter(|&(_,r)|*r!=0).map(|(i,&r)|scores[i][r]).sum::<f64>();
            (retained,count,score)
        };
        let result = solver.project_facts(&slots,&entities,&[0,1,2],&scores,&probabilities,None,&vec![&[0,1,2][..];slots.len()],SolverLimits::default()).unwrap();
        assert!(!result.solution.report.fallback);assert!(valid(&result.solution.labels));
        let mut best = (f64::NEG_INFINITY,0usize,f64::NEG_INFINITY);
        for mut code in 0..729 {
            let mut selected = vec![0;slots.len()];
            for label in &mut selected { *label=code%3;code/=3; }
            if valid(&selected) {
                let candidate=objective(&selected);
                if candidate.0.total_cmp(&best.0).then(candidate.1.cmp(&best.1)).then(candidate.2.total_cmp(&best.2)).is_gt() { best=candidate; }
            }
        }
        let actual = objective(&result.solution.labels);
        assert_eq!(actual.0,best.0);assert_eq!(actual.1,best.1);assert!((actual.2-best.2).abs()<1e-10);
    }
}

#[test]
fn exp004_project_facts_rejects_invalid_metadata_without_panicking() {
    let solver = spec().compile(&labels(),0).unwrap();
    let entities = vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold)];
    let slots = [ConstraintSlot { subject:0,object:1 }];
    assert!(solver.project_facts(&slots,&entities,&[0],&[vec![0.0;3]],&[0.9],None,&[&[0,1,2]],SolverLimits::default()).is_err());
    assert!(solver.project_facts(&slots,&entities,&[0,1],&[vec![0.0;3]],&[f64::NAN],None,&[&[0,1,2]],SolverLimits::default()).is_err());
    for fixed in [vec![],vec![Some(3)]] {
        assert!(solver.project_facts(&slots,&entities,&[0,1],&[vec![0.0;3]],&[0.9],Some(&fixed),&[&[0,1,2]],SolverLimits::default()).is_err());
    }
    assert!(solver.validate_assignments(&slots,&entities,&[0,1],&[3]).is_err());
    assert!(solver.allowed_positive_labels(&[ConstraintSlot { subject:0,object:2 }],&entities).is_err());
}

#[test]
fn exp004_project_facts_rechecks_exclusion_after_learned_subject_grouping() {
    let mut definition = spec();
    definition.rules.retain(|rule| matches!(rule.rule,Rule::MutualExclusion { .. }));
    let solver = definition.compile(&labels(),0).unwrap();
    let entities = (0..4).map(|i|facts(&format!("e{i}"),"person",TypeProvenance::Unknown)).collect::<Vec<_>>();
    let slots = [ConstraintSlot { subject:0,object:2 },ConstraintSlot { subject:1,object:3 }];
    let scores = [vec![1e20,4.0,1.0],vec![1e20,1.0,4.0]];
    let separate = solver.project_facts(&slots,&entities,&[0,1,2,3],&scores,&[0.9,0.8],None,&vec![&[0,1,2][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(separate.solution.labels,vec![1,2]);
    assert!(!solver.validate_assignments(&slots,&entities,&[7,7,8,9],&separate.solution.labels).unwrap());
    let grouped = solver.project_facts(&slots,&entities,&[7,7,8,9],&scores,&[0.9,0.8],None,&vec![&[0,1,2][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(grouped.solution.labels,vec![1,1]);
    assert!(grouped.repaired.is_empty());
    assert!(solver.validate_assignments(&slots,&entities,&[7,7,8,9],&grouped.solution.labels).unwrap());
}

#[test]
fn exp004_project_facts_preserves_trusted_canonical_cardinality_across_provided_ids() {
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let solver = functional_spec().compile(&labels,0).unwrap();
    let mut entities = (0..4).map(|i|facts(&format!("provided-{i}"),"person",TypeProvenance::Provided)).collect::<Vec<_>>();
    entities[0].canonical_id=Some("Q10".into());entities[1].canonical_id=Some("Q10".into());
    entities[2].canonical_id=Some("Q20".into());entities[3].canonical_id=Some("Q30".into());
    let public_ids = entities.iter().map(|entity|entity.id.clone()).collect::<Vec<_>>();
    let groups = [10,20,30,40];
    let slots = [ConstraintSlot { subject:0,object:2 },ConstraintSlot { subject:1,object:3 }];
    assert!(!solver.validate_assignments(&slots,&entities,&groups,&[1,1]).unwrap());
    let result = solver.project_facts(&slots,&entities,&groups,&[vec![1e20,1.0],vec![1e20,1000.0]],
        &[0.9,0.8],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(result.solution.labels,vec![1,0]);
    assert!(solver.validate_assignments(&slots,&entities,&groups,&result.solution.labels).unwrap());
    assert_eq!(entities.iter().map(|entity|entity.id.clone()).collect::<Vec<_>>(),public_ids);
    assert_eq!(groups,[10,20,30,40]);
    entities[3].canonical_id=Some("Q20".into());
    let same_value = solver.project_facts(&slots,&entities,&groups,&[vec![0.0,1.0],vec![0.0,1.0]],
        &[0.9,0.8],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(same_value.solution.labels,vec![1,1],"aliases of one trusted canonical target are one value");
}

#[test]
fn exp004_project_facts_preserves_trusted_canonical_antisymmetry_across_provided_ids() {
    let mut definition = spec();
    definition.rules.retain(|rule| matches!(rule.rule,Rule::Antisymmetric { .. }));
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let solver = definition.compile(&labels,0).unwrap();
    let mut entities = (0..4).map(|i|facts(&format!("provided-{i}"),"person",TypeProvenance::Provided)).collect::<Vec<_>>();
    for (entity,canonical) in entities.iter_mut().zip(["Q10","Q20","Q10","Q20"]) {
        entity.canonical_id=Some(canonical.into());
    }
    let slots = [ConstraintSlot { subject:0,object:1 },ConstraintSlot { subject:3,object:2 }];
    let groups = [0,1,2,3];
    assert!(!solver.validate_assignments(&slots,&entities,&groups,&[1,1]).unwrap());
    let result = solver.project_facts(&slots,&entities,&groups,&[vec![0.0,1.0],vec![0.0,1.0]],
        &[0.9,0.8],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(result.solution.labels,vec![1,0]);
    assert!(solver.validate_assignments(&slots,&entities,&groups,&result.solution.labels).unwrap());
    assert!(solver.validate_assignments(&[ConstraintSlot { subject:0,object:2 }],&entities,&groups,&[1]).unwrap(),
        "trusted equality alone still does not introduce a self-relation mask");
}

#[test]
fn exp004_project_facts_unions_learned_and_trusted_equivalence_transitively() {
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let solver = functional_spec().compile(&labels,0).unwrap();
    let mut entities = (0..5).map(|i|facts(&format!("provided-{i}"),"person",TypeProvenance::Provided)).collect::<Vec<_>>();
    for (entity,canonical) in entities.iter_mut().zip(["Q10","Q10","Q20","Q30","Q40"]) {
        entity.canonical_id=Some(canonical.into());
    }
    // 0~1 is a trusted identity, 1~2 is learned, so structural constraints must also see 0~2.
    let groups = [10,11,11,30,40];
    let slots = [ConstraintSlot { subject:0,object:3 },ConstraintSlot { subject:2,object:4 }];
    assert!(!solver.validate_assignments(&slots,&entities,&groups,&[1,1]).unwrap());
    let result = solver.project_facts(&slots,&entities,&groups,&[vec![0.0,1.0],vec![0.0,1.0]],
        &[0.6,0.9],None,&vec![&[0,1][..];slots.len()],SolverLimits::default()).unwrap();
    assert_eq!(result.solution.labels,vec![0,1]);
    assert!(solver.validate_assignments(&slots,&entities,&groups,&result.solution.labels).unwrap());
}

#[test]
fn committed_labels_restrict_exact_and_limited_fact_projection_without_score_sentinels() {
    let solver=functional_spec().compile(&labels(),0).unwrap();
    let entities=vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),
        facts("c","person",TypeProvenance::Gold)];
    let slots=[ConstraintSlot {subject:0,object:1},ConstraintSlot {subject:0,object:2}];
    let scores=[vec![f64::NEG_INFINITY,3.0,1000.0],vec![f64::NEG_INFINITY,4.0,1000.0]];
    for limits in [SolverLimits::default(),SolverLimits {max_total_assignments:0,..SolverLimits::default()}] {
        let fixed=solver.project_facts(&slots,&entities,&[0,1,2],&scores,&[0.9,0.8],Some(&[Some(1),Some(1)]),&vec![&[0,1,2][..];slots.len()],limits).unwrap();
        assert_eq!(fixed.solution.labels,vec![1,0],"a conflicting committed label is rejected, never replaced");
        assert_eq!(fixed.repaired,vec![1]);
        let mixed=solver.project_facts(&slots,&entities,&[0,1,2],&scores,&[0.9,0.8],Some(&[Some(1),None]),&vec![&[0,1,2][..];slots.len()],limits).unwrap();
        assert_eq!(mixed.solution.labels,vec![1,2],"only an unfixed row may select another positive label");
        let absent=solver.project_facts(&slots,&entities,&[0,1,2],&scores,&[0.9,0.8],Some(&[Some(0),Some(1)]),&vec![&[0,1,2][..];slots.len()],limits).unwrap();
        assert_eq!(absent.solution.labels,vec![0,1],"committed NO_RELATION never becomes a positive fact");
    }
}

#[test]
fn hard_types_reject_a_forbidden_committed_label_even_when_another_positive_is_allowed() {
    let mut definition=spec();
    definition.rules.retain(|rule|matches!(rule.rule,Rule::TypeDomainRange {..}));
    let solver=definition.compile(&labels(),0).unwrap();
    let entities=vec![facts("a","place",TypeProvenance::Provided),facts("b","person",TypeProvenance::Provided)];
    let slots=[ConstraintSlot {subject:0,object:1}];
    let scores=[vec![f64::NAN,f64::NEG_INFINITY,1000.0]];
    for limits in [SolverLimits::default(),SolverLimits {max_total_assignments:0,..SolverLimits::default()}] {
        let fixed=solver.project_facts(&slots,&entities,&[0,1],&scores,&[0.99],Some(&[Some(1)]),&[&[0,1,2]],limits).unwrap();
        assert_eq!(fixed.solution.labels,vec![0]);
        assert_eq!(fixed.repaired,vec![0]);
        let free=solver.project_facts(&slots,&entities,&[0,1],&scores,&[0.99],None,&[&[0,1,2]],limits).unwrap();
        assert_eq!(free.solution.labels,vec![2]);
    }
}

#[test]
fn output_schema_restricts_uncommitted_exact_and_limited_fact_projection() {
    let labels=vec!["NO_RELATION".into(),"redfm:country".into(),"sredfm:country of origin".into()];
    let mut definition=spec();definition.rules.clear();
    let solver=definition.compile(&labels,0).unwrap();
    let entities=vec![facts("a","person",TypeProvenance::Unknown),facts("b","place",TypeProvenance::Unknown)];
    let slots=[ConstraintSlot {subject:0,object:1}];
    let scores=[vec![0.0,-1000.0,1000.0]];
    for limits in [SolverLimits::default(),SolverLimits {max_total_assignments:0,..SolverLimits::default()}] {
        let native=solver.project_facts(&slots,&entities,&[0,1],&scores,&[0.9],None,&[&[0,1]],limits).unwrap();
        assert_eq!(native.solution.labels,vec![1],"foreign high-score alternatives must be absent before projection search");
        let foreign_fixed=solver.project_facts(&slots,&entities,&[0,1],&scores,&[0.9],Some(&[Some(2)]),&[&[0,1]],limits).unwrap();
        assert_eq!(foreign_fixed.solution.labels,vec![0],"foreign commitments have no legal positive output");
    }
}
