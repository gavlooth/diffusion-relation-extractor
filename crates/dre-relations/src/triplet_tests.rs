use super::*;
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
    for round in 0..crate::triplet_head::TRIPLET_ROUNDS{for slot in 0..256{for channel in 0..32{let u=indexed_uniform(17,91,round,slot,4,channel);assert!((0.0..1.0).contains(&u));assert_eq!(u,indexed_uniform(17,91,round,slot,4,channel));}}}
    let original=[indexed_uniform(17,91,2,4,0,3),indexed_uniform(17,91,2,9,0,3)];
    let permuted=[indexed_uniform(17,91,2,9,0,3),indexed_uniform(17,91,2,4,0,3)];assert_eq!(permuted,[original[1],original[0]]);
}
