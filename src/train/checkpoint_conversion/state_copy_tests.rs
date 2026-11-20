//! T9 / T18 law checks on host: a stored one-slot chain (R, s₀, s₁, o₀, o₁ from ρ through W)
//! with leaves π^f_z(v) ∝ exp(w^f_z · e_v) and the stored 2-wide gate groups, against its
//! state copy with f copies per state and the gate grid read at groups of width 2f.
use super::*;

struct Random(u64);
impl Random {
    fn next(&mut self)->f64 {
        self.0=self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z=self.0;z=(z^(z>>30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);z=(z^(z>>27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z^(z>>31))>>11) as f64/(1u64<<53) as f64-0.5
    }
}

const HIDDEN:usize=3;
const VALUES:usize=3;

fn normalised_log(values:&mut [f64]) {
    let total=values.iter().map(|value|value.exp()).sum::<f64>().ln();
    for value in values {*value-=total;}
}

/// The law of one slot: P(v₀ … v₄) for every value tuple, under log ρ `[S]`, log W `[S,S]`, five
/// projections `[H,S]` and value embeddings `[V,H]`, with W gated per group of `width` states by
/// `grid` `[G,G]` and normalised by row (Eq.(11)).
fn slot_law(initial:&[f64],transition:&[f64],projections:&[Vec<f64>],embeddings:&[f64],grid:&[f64],width:usize)->Vec<f64> {
    let states=initial.len();
    let groups=states/width;
    let mut gated=transition.to_vec();
    for z in 0..states {
        let row=&mut gated[z*states..(z+1)*states];
        for (next,value) in row.iter_mut().enumerate() {*value+=grid[(z/width)*groups+next/width];}
        normalised_log(row);
    }
    let leaf=|field:usize,z:usize,v:usize|->f64 {
        let score=|v:usize|(0..HIDDEN).map(|h|projections[field][h*states+z]*embeddings[v*HIDDEN+h]).sum::<f64>();
        let total=(0..VALUES).map(|u|score(u).exp()).sum::<f64>();
        score(v).exp()/total
    };
    let mut law=Vec::new();
    for code in 0..VALUES.pow(5) {
        let values=(0..5).map(|field|code/VALUES.pow(field as u32)%VALUES).collect::<Vec<_>>();
        let mut forward=(0..states).map(|z|initial[z].exp()*leaf(0,z,values[0])).collect::<Vec<_>>();
        for field in 1..5 {
            forward=(0..states).map(|next|(0..states).map(|z|forward[z]*gated[z*states+next].exp()).sum::<f64>()*leaf(field,next,values[field])).collect();
        }
        law.push(forward.iter().sum());
    }
    law
}

#[test]
fn state_copy_keeps_the_stored_law_and_the_grid_meaning() {
    let mut random=Random(5);
    let (stored,copies)=(4usize,3usize);
    let mut initial=(0..stored).map(|_|random.next()*3.0).collect::<Vec<_>>();
    normalised_log(&mut initial);
    let mut transition=(0..stored*stored).map(|_|random.next()*3.0).collect::<Vec<_>>();
    for row in transition.chunks_mut(stored) {normalised_log(row);}
    let projections=(0..5).map(|_|(0..HIDDEN*stored).map(|_|random.next()*2.0).collect::<Vec<_>>()).collect::<Vec<_>>();
    let embeddings=(0..VALUES*HIDDEN).map(|_|random.next()*2.0).collect::<Vec<_>>();
    let groups=stored/2;
    for grid in [vec![0.0;groups*groups],(0..groups*groups).map(|_|random.next()*4.0).collect()] {
        let old=slot_law(&initial,&transition,&projections,&embeddings,&grid,2);
        assert!((old.iter().sum::<f64>()-1.0).abs()<1e-12);
        let zero=vec![0.0;HIDDEN*stored*copies];
        let copied=slot_law(&split_initial(&initial,copies),&split_transition(&transition,stored,copies),
            &projections.iter().map(|weight|split_projection(weight,stored,copies,&zero)).collect::<Vec<_>>(),&embeddings,&grid,2*copies);
        for (a,b) in old.iter().zip(&copied) {assert!((a-b).abs()<1e-13,"stored {a} copied {b}");}
    }
    // The copied rows are normalised, as the bundle check requires.
    for row in split_transition(&transition,stored,copies).chunks(stored*copies) {
        assert!((row.iter().map(|value|value.exp()).sum::<f64>()-1.0).abs()<1e-12);
    }
    assert!((split_initial(&initial,copies).iter().map(|value|value.exp()).sum::<f64>()-1.0).abs()<1e-12);
    // The initialiser's draw is added per copy and breaks the copies' symmetry.
    let noise=(0..HIDDEN*stored*copies).map(|_|random.next()*0.01).collect::<Vec<_>>();
    let widened=split_projection(&projections[0],stored,copies,&noise);
    for h in 0..HIDDEN {for z in 0..stored {for a in 0..copies {
        let at=h*stored*copies+z*copies+a;
        assert_eq!(widened[at],projections[0][h*stored+z]+noise[at]);
    }}}
}
