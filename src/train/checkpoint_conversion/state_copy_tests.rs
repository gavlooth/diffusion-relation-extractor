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
    let hidden=projections[0].len()/states;
    let count=embeddings.len()/hidden;
    let groups=states/width;
    let mut gated=transition.to_vec();
    for z in 0..states {
        let row=&mut gated[z*states..(z+1)*states];
        for (next,value) in row.iter_mut().enumerate() {*value+=grid[(z/width)*groups+next/width];}
        normalised_log(row);
    }
    let leaves=(0..5).map(|field|(0..states).map(|z|{
        let scores=(0..count).map(|v|(0..hidden).map(|h|projections[field][h*states+z]*embeddings[v*hidden+h]).sum::<f64>()).collect::<Vec<_>>();
        let maximum=scores.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        let total=scores.iter().map(|score|(score-maximum).exp()).sum::<f64>();
        scores.iter().map(|score|(score-maximum).exp()/total).collect::<Vec<_>>()
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    let leaf=|field:usize,z:usize,v:usize|leaves[field][z][v];
    let weights=gated.iter().map(|value|value.exp()).collect::<Vec<_>>();
    let mut law=Vec::new();
    for code in 0..count.pow(5) {
        let values=(0..5).map(|field|code/count.pow(field as u32)%count).collect::<Vec<_>>();
        let mut forward=(0..states).map(|z|initial[z].exp()*leaf(0,z,values[0])).collect::<Vec<_>>();
        for field in 1..5 {
            forward=(0..states).map(|next|(0..states).map(|z|forward[z]*weights[z*states+next]).sum::<f64>()*leaf(field,next,values[field])).collect();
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
    // The copy noise is added per copy and breaks the copies' symmetry.
    let noise=(0..HIDDEN*stored*copies).map(|_|random.next()*0.01).collect::<Vec<_>>();
    let widened=split_projection(&projections[0],stored,copies,&noise);
    for h in 0..HIDDEN {for z in 0..stored {for a in 0..copies {
        let at=h*stored*copies+z*copies+a;
        assert_eq!(widened[at],projections[0][h*stored+z]+noise[at]);
    }}}
}

/// T18 on the real bundle: the converted bundle's chain at zero gates against the stored one's
/// within-slot chain at zero root deltas, both read from their weight files: ρ and W exactly the
/// state copy, and the slot law of value embeddings drawn at unit scale (two values per field,
/// 32 tuples) within the shift of the projection columns' copy noise (total variation
/// reported). DRE_STORED_BUNDLE, DRE_CONVERTED_BUNDLE.
#[test]
#[ignore="reads a real stored bundle and its conversion"]
fn real_conversion_keeps_the_stored_slot_law() {
    use burn::store::{bridge,burn_pack::Reader};
    let read=|variable:&str|->std::collections::BTreeMap<String,Vec<f64>> {
        let dir=std::path::PathBuf::from(std::env::var(variable).unwrap_or_else(|_|panic!("{variable} names a bundle")));
        Reader::from_file_exact(dir.join(crate::train::checkpoint_bundle::WEIGHTS_FILE)).unwrap().into_tensors().unwrap().into_iter()
            .filter(|tensor|super::super::SPLIT_PARAMETERS.iter().any(|(old,new,_)|tensor.name==*old||tensor.name==*new))
            .map(|tensor|(tensor.name.clone(),bridge::to_data(&tensor).unwrap().iter::<f64>().collect())).collect()
    };
    let (stored,converted)=(read("DRE_STORED_BUNDLE"),read("DRE_CONVERTED_BUNDLE"));
    let [(initial_name,new_initial,_),(transition_name,new_transition,_),projection_names@..]=super::super::SPLIT_PARAMETERS;
    let (old_states,states)=(stored[initial_name].len(),converted[new_initial].len());
    let copies=states/old_states;
    let difference=|a:&[f64],b:&[f64]|a.iter().zip(b).map(|(a,b)|(a-b).abs()).fold(0.0,f64::max);
    let initial_error=difference(&split_initial(&stored[initial_name],copies),&converted[new_initial]);
    let transition_error=difference(&split_transition(&stored[transition_name],old_states,copies),&converted[new_transition]);
    assert!(initial_error<1e-6&&transition_error<1e-6,"ρ {initial_error}, W {transition_error}");
    let old_projections=projection_names.iter().map(|(old,_,_)|stored[*old].clone()).collect::<Vec<_>>();
    let new_projections=projection_names.iter().map(|(_,new,_)|converted[*new].clone()).collect::<Vec<_>>();
    let hidden=old_projections[0].len()/old_states;
    let mut random=Random(18);
    let mut distances=Vec::new();
    for _ in 0..3 {
        let embeddings=(0..2*hidden).map(|_|random.next()*2.0).collect::<Vec<_>>();
        let old=slot_law(&stored[initial_name],&stored[transition_name],&old_projections,&embeddings,&[0.0],old_states);
        let new=slot_law(&converted[new_initial],&converted[new_transition],&new_projections,&embeddings,&[0.0],states);
        distances.push(old.iter().zip(&new).map(|(a,b)|(a-b).abs()).sum::<f64>()/2.0);
    }
    let projection_shift=old_projections.iter().zip(&new_projections).map(|(old,new)|
        difference(&split_projection(old,old_states,copies,&vec![0.0;new.len()]),new)).fold(0.0,f64::max);
    eprintln!("{}",serde_json::json!({"kind":"real_conversion_slot_law","stored_states":old_states,"states":states,"copies":copies,
        "initial_max_error":initial_error,"transition_max_error":transition_error,"projection_max_shift":projection_shift,
        "slot_law_total_variation":distances}));
}

/// Measurement of item 8 on a real stored bundle (DRE_STORED_BUNDLE): the slot law of the stored
/// chain against its state copy with Normal(0, σ) noise on the copies' projection columns, for the
/// former initialiser draw 0.01/√H, the conversion's η (network peak learning rate) and the plan's
/// 0.02. Value embeddings at unit RMS per element (two values per field, 32 tuples, three draws); reported:
/// total variation, KL(stored ‖ copy) and the largest |Δ log P| over tuples, in nats.
#[test]
#[ignore="reads a real stored bundle"]
fn copy_noise_moves_the_stored_slot_law() {
    use burn::store::{bridge,burn_pack::Reader};
    let dir=std::path::PathBuf::from(std::env::var("DRE_STORED_BUNDLE").expect("DRE_STORED_BUNDLE names a bundle"));
    let stored:std::collections::BTreeMap<String,Vec<f64>>=Reader::from_file_exact(dir.join(crate::train::checkpoint_bundle::WEIGHTS_FILE)).unwrap()
        .into_tensors().unwrap().into_iter().filter(|tensor|super::super::SPLIT_PARAMETERS.iter().any(|(old,_,_)|tensor.name==*old))
        .map(|tensor|(tensor.name.clone(),bridge::to_data(&tensor).unwrap().iter::<f64>().collect())).collect();
    let [(initial_name,_,_),(transition_name,_,_),projection_names@..]=super::super::SPLIT_PARAMETERS;
    let old_states=stored[initial_name].len();
    let copies=1024/old_states;
    let projections=projection_names.iter().map(|(old,_,_)|stored[*old].clone()).collect::<Vec<_>>();
    let hidden=projections[0].len()/old_states;
    let column_rms=(projections.iter().flatten().map(|value|value*value).sum::<f64>()/(5*projections[0].len()) as f64).sqrt();
    let (initial,transition)=(split_initial(&stored[initial_name],copies),split_transition(&stored[transition_name],old_states,copies));
    let mut random=Random(8);
    let mut normal=||{let (u,v)=(random.next()+0.5,random.next()+0.5);(-2.0*(1.0-u).ln()).sqrt()*(std::f64::consts::TAU*v).cos()};
    let embeddings=(0..3).map(|_|(0..2*hidden).map(|_|normal()).collect::<Vec<_>>()).collect::<Vec<_>>();
    let laws=embeddings.iter().map(|embeddings|slot_law(&stored[initial_name],&stored[transition_name],&projections,embeddings,&[0.0],old_states))
        .collect::<Vec<_>>();
    let mut rows=Vec::new();
    for (label,std) in [("former_initialiser",0.01/(hidden as f64).sqrt()),("conversion",crate::config::OptimizerConfig::new().learning_rate),("plan",0.02)] {
        let copied=projections.iter().map(|weight|{
            let noise=(0..weight.len()*copies).map(|_|std*normal()).collect::<Vec<_>>();
            split_projection(weight,old_states,copies,&noise)
        }).collect::<Vec<_>>();
        let (mut variation,mut divergence,mut largest)=(Vec::new(),Vec::new(),0.0f64);
        for (embeddings,old) in embeddings.iter().zip(&laws) {
            let new=slot_law(&initial,&transition,&copied,embeddings,&[0.0],old_states*copies);
            variation.push(old.iter().zip(&new).map(|(a,b)|(a-b).abs()).sum::<f64>()/2.0);
            divergence.push(old.iter().zip(&new).map(|(a,b)|a*(a/b).ln()).sum::<f64>());
            largest=old.iter().zip(&new).map(|(a,b)|(a.ln()-b.ln()).abs()).fold(largest,f64::max);
        }
        rows.push(serde_json::json!({"noise":label,"std":std,"std_over_column_rms":std/column_rms,"total_variation":variation,
            "kl_nats":divergence,"max_abs_log_p_nats":largest}));
    }
    eprintln!("{}",serde_json::json!({"kind":"copy_noise_slot_law","stored_states":old_states,"copies":copies,"hidden":hidden,
        "column_rms":column_rms,"rows":rows}));
}
