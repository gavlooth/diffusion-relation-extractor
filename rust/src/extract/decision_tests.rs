use super::*;

/// F1 of output `h` against truth `y` (bit masks); F1(∅, ∅) = 1.
fn f1(h:u32,y:u32)->f64 {
    let size=h.count_ones()+y.count_ones();
    if size==0 {1.0} else {2.0*f64::from((h&y).count_ones())/f64::from(size)}
}
fn members(mask:u32)->Vec<usize> {(0..32).filter(|bit|mask>>bit&1==1).collect()}
fn mask(facts:&[usize])->u32 {facts.iter().map(|fact|1u32<<fact).sum()}

/// Brute force: the mean F1 of every subset of `allowed` against the samples; best value and the
/// smallest best subset.
fn brute(samples:&[u32],facts:usize,allowed:u32)->(Vec<f64>,f64) {
    let values=(0..1u32<<facts).map(|h|samples.iter().map(|&y|f1(h,y)).sum::<f64>()/samples.len() as f64).collect::<Vec<_>>();
    let best=(0..1u32<<facts).filter(|h|h&!allowed==0).map(|h|values[h as usize]).fold(f64::NEG_INFINITY,f64::max);
    (values,best)
}

struct Random(u64);
impl Random {
    fn next(&mut self)->u64 {
        self.0=self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z=self.0;z=(z^(z>>30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);z=(z^(z>>27)).wrapping_mul(0x94D0_49BB_1331_11EB);z^(z>>31)
    }
    fn uniform(&mut self)->f64 {(self.next()>>11) as f64/(1u64<<53) as f64}
}

fn check(samples:&[u32],facts:usize,allowed:u32) {
    let law=SizeJoint::from_samples(&samples.iter().map(|&y|members(y)).collect::<Vec<_>>(),facts);
    let (values,best)=brute(samples,facts,allowed);
    for h in 0..1u32<<facts {
        assert!((law.expected_f1(&members(h))-values[h as usize]).abs()<1e-12,"E[F1] of {h:b}");
    }
    let flags=(0..facts).map(|fact|allowed>>fact&1==1).collect::<Vec<_>>();
    let decision=decide(&law,&flags);
    assert!((decision.expected_f1-best).abs()<1e-12,"GFM {} against brute force {best}",decision.expected_f1);
    assert!((values[mask(&decision.chosen) as usize]-best).abs()<1e-12);
    assert_eq!(mask(&decision.chosen)&!allowed,0);
}

#[test]
fn gfm_matches_brute_force_on_random_sample_sets() {
    let mut random=Random(7);
    for case in 0..400 {
        let facts=1+case%6;
        let samples=(0..1+case%9).map(|_|(random.next() as u32)&((1<<facts)-1)&(random.next() as u32|random.next() as u32)).collect::<Vec<_>>();
        let allowed=if case%3==0 {(random.next() as u32)&((1<<facts)-1)} else {(1<<facts)-1};
        check(&samples,facts,allowed);
    }
}

#[test]
fn empty_output_wins_when_most_samples_are_empty() {
    // Three of four samples empty: ∅ scores 0.75; {0} scores 2·(1/4)/2 = 0.25.
    let samples=[0,0,0,0b1];
    check(&samples,1,1);
    let law=SizeJoint::from_samples(&samples.iter().map(|&y|members(y)).collect::<Vec<_>>(),1);
    let decision=decide(&law,&[true]);
    assert!(decision.chosen.is_empty());
    assert!((decision.expected_f1-0.75).abs()<1e-15);
    // Every sample empty: the empty output is exact.
    let law=SizeJoint::from_samples(&[vec![],vec![]],3);
    assert_eq!(decide(&law,&[true;3]),Decision{chosen:vec![],expected_f1:1.0});
}

#[test]
fn dependent_facts_match_brute_force() {
    // a and b always occur together (P = 0.4 each), c alone (P = 0.5), one empty document.
    let samples=[0b011,0b011,0b100,0b100,0b100,0b011,0b011,0b100,0b100,0b000];
    check(&samples,3,0b111);
}

/// T17: on a toy output law the sample-based expected F1 converges to the exact E[F1] as R grows.
#[test]
fn sample_expected_f1_converges_to_the_exact_law() {
    let facts=4;
    // A dependent law over subsets of 4 facts, including the empty document.
    let law=[(0b0000,0.10),(0b0011,0.30),(0b0100,0.15),(0b0111,0.20),(0b1000,0.05),(0b1011,0.20)];
    let exact=|h:u32|law.iter().map(|&(y,p)|p*f1(h,y)).sum::<f64>();
    let mut random=Random(11);
    let mut errors=Vec::new();
    for draws in [100usize,10_000,1_000_000] {
        let samples=(0..draws).map(|_|{
            let mut u=random.uniform();
            law.iter().find(|&&(_,p)|{u-=p;u<0.0}).map_or(law[law.len()-1].0,|&(y,_)|y)
        }).map(members).collect::<Vec<_>>();
        let estimate=SizeJoint::from_samples(&samples,facts);
        errors.push((0..1u32<<facts).map(|h|(estimate.expected_f1(&members(h))-exact(h)).abs()).fold(0.0,f64::max));
    }
    assert!(errors[2]<0.005,"largest error at R = 10^6: {}",errors[2]);
    assert!(errors[2]<errors[0],"errors by R: {errors:?}");
}
