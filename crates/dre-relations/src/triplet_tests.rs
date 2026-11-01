use super::*;
fn fact(start:usize,relation:usize)->TripletCandidate{TripletCandidate{value:TripletValue::Fact{subject:RawSpan{start,end:start+1},relation,object:RawSpan{start:8,end:9}},tokens:[0,0,2,2],byte_offsets:[0,1,0,1],probability:Some(0.4)}}
#[test]
fn continuous_repeats_follow_raw_centers_and_reset_on_change(){
    let mut state=ContinuousSlotEvidence::default();let initial=fact(0,1);
    state.observe(Some(&initial),0);assert_eq!(state.repeats,[1;CONTINUOUS_FIELDS]);
    state.observe(Some(&initial),0);assert_eq!(state.repeats,[2;CONTINUOUS_FIELDS]);
    let mut equivalent=initial;equivalent.tokens=[1,1,3,3];equivalent.byte_offsets=[2,3,4,5];
    state.observe(Some(&equivalent),0);assert_eq!(state.repeats,[3;CONTINUOUS_FIELDS],"token addressing does not change a raw center");
    state.observe(Some(&fact(2,2)),0);
    assert_eq!(state.repeats,[1,1,1,4,4,1,1,4,4]);
    assert_eq!(state.centers[0],Some(FieldCenter::Relation(2)));assert_eq!(state.centers[1],Some(FieldCenter::Boundary(2)));
}
#[test]
fn empty_has_only_a_relation_center_and_no_endpoint_history(){
    let mut state=ContinuousSlotEvidence::default();state.observe(Some(&fact(0,1)),0);
    let empty=TripletCandidate{value:TripletValue::Empty,tokens:[123;4],byte_offsets:[321;4],probability:Some(1.0)};
    state.observe(Some(&empty),0);assert_eq!(state.centers[0],Some(FieldCenter::Relation(0)));
    assert!(state.centers[1..].iter().all(Option::is_none));assert_eq!(state.repeats,[1,0,0,0,0,0,0,0,0]);
    state.observe(Some(&empty),0);assert_eq!(state.repeats[0],2);
    state.observe(Some(&fact(0,1)),0);assert_eq!(state.repeats,[1;CONTINUOUS_FIELDS],"a revived positive does not inherit old endpoint repeats");
    state.observe(None,0);assert_eq!(state.centers,[None;CONTINUOUS_FIELDS]);assert_eq!(state.repeats,[0;CONTINUOUS_FIELDS]);
}
#[test]
fn exact_observation_flags_survive_new_draws(){let mut state=ContinuousSlotEvidence::default();state.exact_known[0]=true;state.exact_known[8]=true;state.observe(Some(&fact(0,1)),0);assert!(state.exact_known[0]&&state.exact_known[8]);}
#[test]
fn roundoff_clamps_are_bounded_and_countable_without_renormalizing(){
    assert_eq!(probability_with_roundoff(0.4).unwrap(),(0.4,false));
    assert_eq!(probability_with_roundoff(1.0+PROBABILITY_ROUNDOFF_TOLERANCE/2.0).unwrap(),(1.0,true));
    assert_eq!(probability_with_roundoff(-PROBABILITY_ROUNDOFF_TOLERANCE/2.0).unwrap(),(0.0,true));
    for value in [1.0+2.0*PROBABILITY_ROUNDOFF_TOLERANCE,-2.0*PROBABILITY_ROUNDOFF_TOLERANCE,f64::NAN,f64::INFINITY]{assert!(probability_with_roundoff(value).is_err());}
}
#[test]
fn raw_span_checks_exact_nonempty_utf8(){let source="é Bob 東京";assert_eq!(RawSpan::new(source,0,2).unwrap(),RawSpan{start:0,end:2});for (a,b) in [(1,2),(0,0),(2,100)]{assert!(RawSpan::new(source,a,b).is_err());}}
#[test]
fn complete_event_hungarian_keeps_inventory_and_reports_overflow(){
    let matched=match_triplet_costs(&[vec![5.0,1.0,9.0],vec![1.0,8.0,9.0]],3).unwrap();assert_eq!(matched.matches,vec![(0,1),(1,0)]);assert_eq!(matched.unmatched_slots,vec![2]);
    let overflow=match_triplet_costs(&[vec![3.0],vec![2.0],vec![1.0]],1).unwrap();assert_eq!(overflow.matches,vec![(0,2)]);assert_eq!(overflow.unmatched_gold,vec![0,1]);
    assert_eq!(match_triplet_costs(&[vec![0.0,0.0],vec![0.0,0.0]],2).unwrap().matches,vec![(0,0),(1,1)]);
    assert!(match_triplet_costs(&[vec![f64::NAN]],1).is_err());assert!(match_triplet_costs(&[vec![1.0]],2).is_err());
}
#[test]
fn indexed_rng_uses_only_stable_logical_identities_and_is_strictly_below_one(){
    for round in 0..10{for slot in 0..256{for channel in 0..32{let u=indexed_uniform(17,91,round,slot,4,channel);assert!((0.0..1.0).contains(&u));assert_eq!(u,indexed_uniform(17,91,round,slot,4,channel));}}}
    let original=[indexed_uniform(17,91,2,4,0,3),indexed_uniform(17,91,2,9,0,3)];
    let permuted=[indexed_uniform(17,91,2,9,0,3),indexed_uniform(17,91,2,4,0,3)];assert_eq!(permuted,[original[1],original[0]]);
}
