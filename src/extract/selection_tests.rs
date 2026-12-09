use super::*;
use dre_relations::factor_constraints::SolverLimits;

fn default_limits() -> SolverLimits {
    SolverLimits { max_component_slots: 10, max_assignments: 65_536, max_total_assignments: 65_536 }
}

#[test]
fn h158_gfm_repair_breaks_exact_ties_by_mean_then_canonical_key() {
    let keys = vec![vec![0]; 4];
    let allowed = [true, true, false, false];
    let only_one = |set: &[usize]| Ok(set.len() <= 1);
    let limits = default_limits();
    let law = SizeJoint::from_samples(&[vec![0], vec![1, 2, 3], vec![1, 2, 3], vec![2]], 4);
    assert_eq!(law.column(0, 1), law.column(1, 1));
    assert!(law.probability(1) > law.probability(0));
    assert_eq!(select(&law, &allowed, &keys, limits, only_one).unwrap().chosen, [false, true, false, false]);
    let law = SizeJoint::from_samples(&[vec![1], vec![0]], 4);
    assert_eq!(law.probability(0), law.probability(1));
    assert_eq!(select(&law, &allowed, &keys, limits, only_one).unwrap().chosen, [true, false, false, false]);
}

struct Random(u64);
impl Random {
    fn next(&mut self)->u64 {
        self.0=self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z=self.0;z=(z^(z>>30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);z=(z^(z>>27)).wrapping_mul(0x94D0_49BB_1331_11EB);z^(z>>31)
    }
}

fn members(mask:u32)->Vec<usize> {(0..32).filter(|bit|mask>>bit&1==1).collect()}

/// With forbidden pairs inside components the choice equals brute force over the legal pool.
#[test]
fn wave4b_constrained_choice_matches_brute_force_over_the_pool() {
    let mut random=Random(21);
    let limits=SolverLimits{max_component_slots:10,max_assignments:1<<12,max_total_assignments:1<<16};
    for case in 0..300 {
        let facts=2+case%6;
        let samples=(0..2+case%7).map(|_|members((random.next() as u32)&((1<<facts)-1))).collect::<Vec<_>>();
        let law=SizeJoint::from_samples(&samples,facts);
        let keys=(0..facts).map(|_|vec![(random.next()%3) as usize]).collect::<Vec<_>>();
        let forbidden=(0..facts).flat_map(|a|(a+1..facts).map(move |b|(a,b))).filter(|_|random.next()%3==0).collect::<Vec<_>>();
        // Pairs only bind inside a component, as the rules' components promise.
        let feasible=|set:&[usize]|->Result<bool,ExtractError> {
            Ok(!forbidden.iter().any(|&(a,b)|keys[a]==keys[b]&&set.contains(&a)&&set.contains(&b)))
        };
        let legal=vec![true;facts];
        let selection=select(&law,&legal,&keys,limits,feasible).unwrap();
        let best=(0..1u32<<facts).filter(|&h|feasible(&members(h)).unwrap())
            .map(|h|law.expected_f1(&members(h))).fold(f64::NEG_INFINITY,f64::max);
        let chosen=(0..facts).filter(|&i|selection.chosen[i]).collect::<Vec<_>>();
        assert!(feasible(&chosen).unwrap());
        assert!((law.expected_f1(&chosen)-best).abs()<1e-12,"case {case}: {} against {best}",law.expected_f1(&chosen));
        if feasible(&selection.decision.chosen).unwrap() {assert_eq!(chosen,selection.decision.chosen);}
    }
}

#[test]
fn wave4b_constraint_repair_substitutes_a_candidate_outside_the_initial_choice() {
    let law = SizeJoint::from_scored_samples(&[
        vec![(0, 1.0), (1, 0.9)],
        vec![(0, 1.0), (1, 0.9)],
        vec![(0, 0.6), (2, 0.8)],
        vec![(0, 0.6), (2, 0.8)],
    ], 3);
    let selected = select(&law, &[true; 3], &[vec![0], vec![0], vec![0]], default_limits(), |facts| {
        Ok(!(facts.contains(&0) && facts.contains(&1)))
    }).unwrap();
    assert_eq!(selected.decision.chosen, [0, 1]);
    assert_eq!(selected.chosen, [true, false, true]);
    assert_eq!(selected.repaired, [false, true, false]);
}

/// The global ceiling includes greedy fallback work, not only exact enumeration.
#[test]
fn fallback_components_share_the_total_assignment_budget() {
    let law=SizeJoint::from_samples(&[vec![0,1,2,3,4,5]],6);
    let keys=vec![vec![0],vec![0],vec![1],vec![1],vec![2],vec![2]];
    let limits=SolverLimits{max_component_slots:0,max_assignments:2,max_total_assignments:3};
    let selection=select(&law,&[true;6],&keys,limits,|set| {
        Ok((0..3).all(|key|set.iter().filter(|&&fact|keys[fact][0]==key).count()<=1))
    }).unwrap();
    assert_eq!(selection.components.iter().map(|component|component.assignments).collect::<Vec<_>>(),vec![2,1,0]);
    assert!(selection.components.iter().all(|component|component.status==ComponentStatus::FallbackSizeLimit));
    assert_eq!(selection.chosen.iter().filter(|&&chosen|chosen).count(),2);
}
