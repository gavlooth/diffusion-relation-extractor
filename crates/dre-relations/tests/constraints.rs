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
fn functional_spec() -> OntologyConstraints {
    let mut definition = spec();
    definition.rules.retain(|rule| matches!(rule.rule, Rule::Cardinality { .. }));
    definition
}
#[test]
fn constraints_hard_rules_agree_with_an_independent_exhaustive_oracle() {
    let solver=spec().compile(&labels(),0).unwrap();
    let entities=vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Provided),facts("c","person",TypeProvenance::Gold)];
    let slots:Vec<_>=(0..3).flat_map(|s|(0..3).filter(move |&o|o!=s).map(move |o|ConstraintSlot{subject:s,object:o})).collect();
    let valid=|assignment:&[usize]| {
        for i in 0..6 {for j in i+1..6 {
            if assignment[i]==1 && assignment[j]==1 {
                if slots[i].subject==slots[j].object && slots[i].object==slots[j].subject{return false;}
                if slots[i].subject==slots[j].subject && slots[i].object!=slots[j].object{return false;}
            }
            if slots[i].subject==slots[j].subject && assignment[i]!=0 && assignment[j]!=0 && assignment[i]!=assignment[j]{return false;}
        }} true
    };
    let mut accepted=0;
    for mut code in 0..729 {
        let mut assignment=vec![0;6];for r in &mut assignment{*r=code%3;code/=3;}
        let actual=solver.validate_assignments(&slots,&entities,&[0,1,2],&assignment).unwrap();
        assert_eq!(actual,valid(&assignment),"{assignment:?}");
        accepted+=usize::from(actual);
    }
    assert!(accepted>0&&accepted<729,"the oracle must both accept and reject assignments");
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
    assert!(solver.validate_assignments(&reverse,&entities,&[0,1],&[1,1]).unwrap(),"declared antisymmetry exception survives");
    entities[0].id="a".into();
    assert!(!solver.validate_assignments(&reverse,&entities,&[0,1],&[1,1]).unwrap());
}

#[test]
fn constraints_canonical_aliases_are_one_value_and_keep_declared_exceptions() {
    let solver=spec().compile(&labels(),0).unwrap();
    let mut entities=vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold),facts("b_alias","person",TypeProvenance::Gold)];
    let slots=[ConstraintSlot{subject:0,object:1},ConstraintSlot{subject:0,object:2}];
    assert!(!solver.validate_assignments(&slots,&entities,&[0,1,2],&[1,1]).unwrap());
    entities[1].canonical_id=Some("Q2".into());entities[2].canonical_id=Some("Q2".into());
    assert!(solver.validate_assignments(&slots,&entities,&[0,1,2],&[1,1]).unwrap(),"two mentions of one canonical value do not violate functionality");
    entities[0].types=vec!["place".into()];entities[0].canonical_id=Some("exception".into());
    assert!(solver.allowed_labels(&slots,&entities).iter().all(|row|row[1]));
}

#[test]
fn allowed_positive_labels_leave_no_relation_out_and_hard_checks_ignore_scores() {
    let mut definition = spec();
    definition.rules.clear();
    let solver = definition.compile(&labels(), 0).unwrap();
    let entities = vec![facts("a","person",TypeProvenance::Unknown),
        facts("b","person",TypeProvenance::Unknown),facts("c","person",TypeProvenance::Unknown)];
    let slots = [ConstraintSlot { subject:0,object:1 },ConstraintSlot { subject:0,object:2 }];
    assert!(solver.validate_assignments(&slots,&entities,&[7,7,9],&[1,1]).unwrap());
    let allowed = solver.allowed_positive_labels(&slots,&entities).unwrap();
    assert_eq!(allowed,vec![vec![false,true,true];2]);
}

#[test]
fn learned_groups_override_native_ids_for_structural_factors_but_not_trusted_exceptions() {
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let mut definition = functional_spec();
    let mut entities = (0..4).map(|i|facts(&format!("e{i}"),"person",TypeProvenance::Gold)).collect::<Vec<_>>();
    for (i,entity) in entities.iter_mut().enumerate() { entity.canonical_id=Some(format!("Q{i}")); }
    let slots = [ConstraintSlot { subject:0,object:2 },ConstraintSlot { subject:1,object:3 }];
    let solver = definition.compile(&labels,0).unwrap();
    assert!(solver.validate_assignments(&slots,&entities,&[0,1,2,3],&[1,1]).unwrap());
    assert!(!solver.validate_assignments(&slots,&entities,&[7,7,8,9],&[1,1]).unwrap());
    assert!(solver.validate_assignments(&slots,&entities,&[7,7,8,8],&[1,1]).unwrap(),"one final target group is one distinct value");
    definition.rules[0].exceptions=vec!["Q0".into()];
    let excepted = definition.compile(&labels,0).unwrap();
    assert!(excepted.validate_assignments(&slots,&entities,&[7,7,8,9],&[1,1]).unwrap(),"trusted source exceptions survive learned identities");
}

#[test]
fn hard_types_do_not_use_predicted_types() {
    let mut definition = spec();
    definition.rules.retain(|rule| matches!(rule.rule,Rule::TypeDomainRange { .. }));
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let solver = definition.compile(&labels,0).unwrap();
    let mut entities = vec![facts("a","place",TypeProvenance::Gold),facts("b","person",TypeProvenance::Provided)];
    let slots = [ConstraintSlot { subject:0,object:1 }];
    assert!(!solver.validate_assignments(&slots,&entities,&[3,4],&[1]).unwrap());
    for (provenance,complete) in [(TypeProvenance::Predicted,true),(TypeProvenance::Unknown,true),
        (TypeProvenance::Gold,false),(TypeProvenance::Provided,false)]{
        entities[0].provenance=provenance;entities[0].types_complete=complete;
        assert!(solver.validate_assignments(&slots,&entities,&[3,4],&[1]).unwrap(),"uncertain or incomplete types cannot reject a fact");
    }
    entities[0].provenance=TypeProvenance::Gold;entities[0].types_complete=true;
    entities[0].canonical_id=Some("exception".into());
    assert!(solver.validate_assignments(&slots,&entities,&[3,4],&[1]).unwrap());
}

#[test]
fn invalid_shapes_are_errors_not_panics() {
    let solver = spec().compile(&labels(),0).unwrap();
    let entities = vec![facts("a","person",TypeProvenance::Gold),facts("b","person",TypeProvenance::Gold)];
    let slots = [ConstraintSlot { subject:0,object:1 }];
    assert!(solver.validate_assignments(&slots,&entities,&[0,1],&[3]).is_err());
    assert!(solver.validate_assignments(&slots,&entities,&[0],&[1]).is_err());
    assert!(solver.allowed_positive_labels(&[ConstraintSlot { subject:0,object:2 }],&entities).is_err());
}

#[test]
fn learned_subject_grouping_turns_distinct_subject_exclusion_into_a_violation() {
    let mut definition = spec();
    definition.rules.retain(|rule| matches!(rule.rule,Rule::MutualExclusion { .. }));
    let solver = definition.compile(&labels(),0).unwrap();
    let entities = (0..4).map(|i|facts(&format!("e{i}"),"person",TypeProvenance::Unknown)).collect::<Vec<_>>();
    let slots = [ConstraintSlot { subject:0,object:2 },ConstraintSlot { subject:1,object:3 }];
    assert!(solver.validate_assignments(&slots,&entities,&[0,1,2,3],&[1,2]).unwrap());
    assert!(!solver.validate_assignments(&slots,&entities,&[7,7,8,9],&[1,2]).unwrap());
    assert!(solver.validate_assignments(&slots,&entities,&[7,7,8,9],&[1,1]).unwrap());
}

#[test]
fn trusted_canonical_cardinality_holds_across_provided_ids() {
    let labels = vec!["NO_RELATION".into(),"toy:a".into()];
    let solver = functional_spec().compile(&labels,0).unwrap();
    let mut entities = (0..4).map(|i|facts(&format!("provided-{i}"),"person",TypeProvenance::Provided)).collect::<Vec<_>>();
    entities[0].canonical_id=Some("Q10".into());entities[1].canonical_id=Some("Q10".into());
    entities[2].canonical_id=Some("Q20".into());entities[3].canonical_id=Some("Q30".into());
    let groups = [10,20,30,40];
    let slots = [ConstraintSlot { subject:0,object:2 },ConstraintSlot { subject:1,object:3 }];
    assert!(!solver.validate_assignments(&slots,&entities,&groups,&[1,1]).unwrap());
    assert!(solver.validate_assignments(&slots,&entities,&groups,&[1,0]).unwrap());
    entities[3].canonical_id=Some("Q20".into());
    assert!(solver.validate_assignments(&slots,&entities,&groups,&[1,1]).unwrap(),"aliases of one trusted canonical target are one value");
}

#[test]
fn trusted_canonical_antisymmetry_holds_across_provided_ids() {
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
    assert!(solver.validate_assignments(&slots,&entities,&groups,&[1,0]).unwrap());
    assert!(solver.validate_assignments(&[ConstraintSlot { subject:0,object:2 }],&entities,&groups,&[1]).unwrap(),
        "trusted equality alone still does not introduce a self-relation mask");
}

#[test]
fn learned_and_trusted_equivalence_union_transitively() {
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
    assert!(solver.validate_assignments(&slots,&entities,&groups,&[0,1]).unwrap());
}
