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
    let result=solver.solve(&slots,&entities,&[vec![0.0,9.0,0.0],vec![0.0,9.0,0.0]],SolverLimits{max_component_slots:1,max_assignments:1}).unwrap();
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
    let solution=solver.solve(&slots,&entities,&[vec![0.0,10.0,-1.0],vec![0.0,10.0,-1.0]],SolverLimits{max_component_slots:1,max_assignments:3}).unwrap();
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
