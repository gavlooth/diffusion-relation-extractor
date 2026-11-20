//! CPU checks of the slot sets and the soft-masked reverse call (docs/soft_masked_diffusion_design.md
//! §B4, §B6) on the cube CPU backend: reveals follow the masked schedule's 1/j law, every next state
//! is jointly possible under the circuit, the soft mask is the call's circuit marginals carried by
//! logical slot, the set follows the count's upper limit, the last call reveals a complete document,
//! and documents of different set sizes share one padded batch.
use super::*;
use dre_core::BatchLayout;
use dre_relations::SourcePointerDocument;
use dre_relations::triplet_head::{TripletDenoiser,TripletDenoiserConfig};

const LABELS:usize=2;
const NO_RELATION:usize=0;
const CAPACITY:usize=3;
const WIDTH:usize=4;

fn relation_vectors(device:&Device)->Tensor<2> {
    Tensor::from_data(TensorData::new((0..LABELS*WIDTH).map(|index|((index+1) as f32*0.37).sin()).collect::<Vec<_>>(),[LABELS,WIDTH]),device)
}

/// Two rows, one two-token document each.
fn fixture(device:&Device)->(TripletDenoiser,BatchLayout,SourcePointerContext) {
    device.seed(1507);
    let head=TripletDenoiserConfig::new().with_hidden(WIDTH).with_heads(1).with_head_dim(WIDTH)
        .with_graph_hidden(WIDTH).with_circuit_states(2).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2],vec![2]],2),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1],vec![1]]).unwrap();
    let source=Tensor::<3>::from_data(TensorData::new((0..2*2*WIDTH).map(|index|((index+3) as f32*0.29).cos()).collect::<Vec<_>>(),[2,2,WIDTH]),device);
    let documents=[SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        SourcePointerDocument{row:1,document:0,first_token:0,text:"cd",token_offsets:&[(0,1),(1,2)]}];
    let context=SourcePointerContext::new_padded(&plan,source,&documents,head.pointer_head.none.val(),4).unwrap();
    (head,layout,context)
}

/// T6 (rate): the reveal mark of a hidden field is Bernoulli(1/j) at every call (j = K − call).
#[test]
fn reveal_marks_follow_the_masked_schedule_rate() {
    for call in 0..TRIPLET_STEPS {
        let time=TRIPLET_STEPS-call;let samples=20_000usize;
        let marked=(0..samples).filter(|&index|reveal_mark(17,index as u64/50,call,index/5%10,index%5)).count();
        let (mean,rate)=(marked as f64/samples as f64,1.0/time as f64);
        let error=(rate*(1.0-rate)/samples as f64).sqrt();
        assert!((mean-rate).abs()<=4.0*error+1e-12,"call {call}: mark rate {mean} against 1/j = {rate}");
    }
}

/// T2 (design §D5): K reverse calls with the exact denoiser of a toy law and no re-masking draw the
/// toy law, the count included. Three slots, each a relation (EMPTY, r₁, r₂) and an endpoint (⊥,
/// NONE, a token); the C positive slots are the prefix and the others are EMPTY with ⊥. Each call
/// draws X̂ from the law given the revealed fields and reveals, with X̂'s values, the hidden fields
/// `reveal_mark` marks; the last call reveals every field left.
#[test]
fn reverse_calls_with_the_exact_denoiser_draw_the_toy_law_and_count() {
    const SLOTS:usize=3;const DRAW_CHANNEL:usize=0x4452_4157;
    type Document=[[usize;2];SLOTS];
    let mut documents=Vec::<Document>::new();
    for count in 0..=SLOTS {for code in 0..4usize.pow(count as u32) {
        documents.push(std::array::from_fn(|slot|if slot<count {let pair=code/4usize.pow(slot as u32)%4;[1+pair%2,1+pair/2]} else {[0,0]}));
    }}
    let raw=(0..documents.len()).map(|index|0.2+((index as u64*7919+104_729)%97) as f64/97.0).collect::<Vec<_>>();
    let total:f64=raw.iter().sum();let law=raw.iter().map(|value|value/total).collect::<Vec<_>>();
    let count=|document:&Document|document.iter().take_while(|slot|slot[0]!=0).count();
    let (seed,samples)=(23u64,20_000usize);
    let mut histogram=vec![0usize;documents.len()];
    for key in 0..samples as u64 {
        let mut state=[[None::<usize>;2];SLOTS];
        for call in 0..TRIPLET_STEPS {
            let agree=|document:&Document|(0..SLOTS).all(|slot|(0..2).all(|field|state[slot][field].is_none_or(|value|value==document[slot][field])));
            let mass=documents.iter().zip(&law).map(|(document,p)|if agree(document) {*p} else {0.0}).collect::<Vec<_>>();
            let mut target=f64::from(indexed_uniform(seed,key,call,0,0,DRAW_CHANNEL))*mass.iter().sum::<f64>();
            let drawn=mass.iter().position(|&p|{target-=p;p>0.0&&target<0.0})
                .unwrap_or_else(||mass.iter().rposition(|&p|p>0.0).expect("the revealed fields are possible"));
            for slot in 0..SLOTS {for field in 0..2 {
                if state[slot][field].is_none()&&reveal_mark(seed,key,call,slot,field) {state[slot][field]=Some(documents[drawn][slot][field]);}
            }}
        }
        let complete:Document=std::array::from_fn(|slot|std::array::from_fn(|field|state[slot][field].expect("the last call reveals every field")));
        histogram[documents.iter().position(|document|*document==complete).expect("the reverse ends on a possible document")]+=1;
    }
    let z=|observed:usize,p:f64|(observed as f64-samples as f64*p)/(samples as f64*p*(1.0-p)).sqrt();
    let worst=histogram.iter().zip(&law).map(|(&observed,&p)|z(observed,p).abs()).fold(0.0,f64::max);
    assert!(worst<4.0,"documents: worst |z| {worst}");
    for c in 0..=SLOTS {
        let p:f64=documents.iter().zip(&law).filter(|(document,_)|count(document)==c).map(|(_,p)|p).sum();
        let observed:usize=documents.iter().zip(&histogram).filter(|(document,_)|count(document)==c).map(|(_,n)|n).sum();
        assert!(z(observed,p).abs()<4.0,"count {c}: {observed} draws against probability {p}");
    }
}

/// The places rule (design §B4 step 4): the count follows the marks — every marked hidden field
/// at or above the lower limit is revealed and the lowest marked slot from C* is revealed EMPTY
/// with its marked fields — the revealed fields that hold the new lower limit stay, nothing above
/// the EMPTY stays, and the places left go in score order below the new lower limit, so a
/// revealed field is dropped only for fields scoring at least as high and the places are filled
/// unless the candidates run out.
#[test]
fn places_are_filled_with_fields_that_stay() {
    let place=|score:f64,slot:usize,kept:bool,marked:bool,item:usize|Place{score,slot,kept,marked,item};
    // Lower limit 2 (revealed fields at slots 0, 1), C* = 4, upper limit 6 (revealed EMPTY);
    // a marked hidden field at slot 3, a mark at slot 5 of X̂'s EMPTY region.
    let candidates=vec![place(-0.7,0,true,false,0),place(-2.0,1,true,false,1),place(-0.01,6,true,false,2),
        place(-0.3,0,false,false,3),place(-1.5,2,false,false,4),place(-3.0,3,false,true,5),place(-0.2,3,false,false,6)];
    let marked=|slot:usize,field:usize|(slot,field)==(5,1);
    let selection=select_places(candidates.clone(),5,2,4,6,2,marked);
    assert_eq!(selection.empty,Some((5,vec![1])),"the lowest marked slot from C* is revealed EMPTY");
    assert_eq!(selection.chosen.iter().map(|place|place.item).collect::<Vec<_>>(),vec![5,6,3,0],
        "the marked field at slot 3 moves the lower limit to 4, the EMPTY at 5 implies the revealed EMPTY at 6, three places go by score below 4");
    let unmarked=candidates.iter().map(|place|Place{marked:false,..*place}).collect::<Vec<_>>();
    let selection=select_places(unmarked,5,2,4,6,2,|_,_|false);
    assert_eq!(selection.empty,None);
    assert_eq!(selection.chosen.iter().map(|place|place.item).collect::<Vec<_>>(),vec![1,2,3,0],
        "slot 1 holds the lower limit and the EMPTY at 6 the upper one; fields at or above the lower limit wait for their marks; the candidates run out");
    // Random cases.
    for case in 0..2_000u64 {
        let uniform=|index:u64|f64::from(indexed_uniform(31,case,0,index as usize,0,7));
        let lower=(uniform(0)*4.0) as usize;let drawn=lower+(uniform(1)*3.0) as usize;let end=drawn+(uniform(2)*3.0) as usize;
        let mut candidates=Vec::new();let mut places=0;
        for slot in 0..drawn {for field in 0..2 {
            let index=(10+slot*2+field) as u64;
            let kept=slot<lower&&(uniform(index)<0.5||(slot+1==lower&&field==0));
            let marked=!kept&&uniform(index+40)<0.3;
            places+=usize::from(kept||marked);
            candidates.push(place((uniform(index+80)-1.0)*3.0,slot,kept,marked,candidates.len()));
        }}
        if uniform(3)<0.5 {candidates.push(place(-0.1,end,true,false,candidates.len()));places+=1;}
        let marked=|slot:usize,field:usize|uniform((200+slot*2+field) as u64)<0.3;
        places+=(drawn..end).flat_map(|slot|(0..2).map(move |field|(slot,field))).filter(|&(slot,field)|marked(slot,field)).count();
        let Selection{chosen,empty}=select_places(candidates.clone(),places,lower,drawn,end,2,marked);
        let first=(drawn..end).find(|&slot|(0..2).any(|field|marked(slot,field)));
        assert_eq!(empty.as_ref().map(|(slot,_)|*slot),first,"case {case}: EMPTY at the lowest marked slot from C*");
        let stays=|place:&Place<usize>|empty.as_ref().is_none_or(|(slot,_)|place.slot<=*slot);
        assert!(chosen.iter().all(stays),"case {case}: nothing above the EMPTY");
        let forced=|place:&Place<usize>|!place.kept&&place.marked&&place.slot>=lower;
        let held=candidates.iter().filter(|place|forced(place)).fold(lower,|held,place|held.max(place.slot+1));
        for candidate in candidates.iter().filter(|place|stays(place)) {
            let holds=forced(candidate)||(candidate.kept&&candidate.slot+1>=held);
            if holds {assert!(chosen.contains(candidate),"case {case}: a field that moves or holds a count limit is chosen");}
            if !holds&&candidate.slot>=held {assert!(!chosen.contains(candidate),"case {case}: confidence reveals nothing at or above the lower limit");}
        }
        let filled=chosen.len()+empty.as_ref().map_or(0,|(_,fields)|fields.len());
        let pool=candidates.iter().filter(|place|stays(place)&&place.slot<held&&!forced(place)&&!(place.kept&&place.slot+1>=held)).collect::<Vec<_>>();
        assert!(filled==places||pool.iter().all(|place|chosen.contains(place)),"case {case}: places filled unless the candidates run out");
        for dropped in pool.iter().filter(|place|place.kept&&!chosen.contains(place)) {
            assert!(pool.iter().filter(|place|chosen.contains(place)).all(|place|place.score>=dropped.score),
                "case {case}: a revealed field lost its place to a field scoring lower");
        }
    }
}

/// T2 under the extraction's selection (design §B4 step 4, outside the bound): the toy law of T2,
/// the exact denoiser, and at each call `select_places` with the exact leave-one-out of revealed
/// fields and the exact marginal of X̂'s values on slots below C*. Confidence ordering is not the
/// masked reverse, so the document law is only reported; the count follows the marks, so the
/// count law is kept.
#[test]
fn exact_denoiser_with_selected_places_keeps_the_toy_count_law() {
    const SLOTS:usize=3;const DRAW_CHANNEL:usize=0x4452_4157;
    type Document=[[usize;2];SLOTS];
    let mut documents=Vec::<Document>::new();
    for count in 0..=SLOTS {for code in 0..4usize.pow(count as u32) {
        documents.push(std::array::from_fn(|slot|if slot<count {let pair=code/4usize.pow(slot as u32)%4;[1+pair%2,1+pair/2]} else {[0,0]}));
    }}
    let raw=(0..documents.len()).map(|index|0.2+((index as u64*7919+104_729)%97) as f64/97.0).collect::<Vec<_>>();
    let total:f64=raw.iter().sum();let law=raw.iter().map(|value|value/total).collect::<Vec<_>>();
    let count=|document:&Document|document.iter().take_while(|slot|slot[0]!=0).count();
    type State=[[Option<usize>;2];SLOTS];
    let mass=|state:&State|documents.iter().zip(&law).filter(|(document,_)|mass_agrees(state,document)).map(|(_,p)|p).sum::<f64>();
    let (seed,samples)=(23u64,20_000usize);
    let mut histogram=vec![0usize;documents.len()];
    for key in 0..samples as u64 {
        let mut state:State=[[None;2];SLOTS];
        for call in 0..TRIPLET_STEPS {
            // ⊥ is 0 in both fields here, as EMPTY is.
            let upper=(0..SLOTS).find(|&slot|state[slot].contains(&Some(0)));
            let lower=(0..SLOTS).rfind(|&slot|state[slot].iter().any(|value|value.is_some_and(|value|value!=0))).map_or(0,|slot|slot+1);
            let all=mass(&state);
            let weights=documents.iter().zip(&law).map(|(document,p)|if mass_agrees(&state,document) {*p} else {0.0}).collect::<Vec<_>>();
            let mut target=f64::from(indexed_uniform(seed,key,call,0,0,DRAW_CHANNEL))*weights.iter().sum::<f64>();
            let drawn=weights.iter().position(|&p|{target-=p;p>0.0&&target<0.0})
                .unwrap_or_else(||weights.iter().rposition(|&p|p>0.0).expect("the revealed fields are possible"));
            let (document,drawn)=(documents[drawn],count(&documents[drawn]));
            let set=upper.map_or(SLOTS,|upper|upper+1);
            let marked=|slot:usize,field:usize|state[slot][field].is_none()&&reveal_mark(seed,key,call,slot,field);
            let mut candidates=Vec::new();let mut places=0;
            for slot in 0..set {for field in 0..2 {
                if let Some(value)=state[slot][field] {
                    let mut without=state;without[slot][field]=None;
                    candidates.push(Place{score:(all/mass(&without)).ln(),slot,kept:true,marked:false,item:(slot,field,value)});
                    places+=1;
                } else {
                    places+=usize::from(marked(slot,field));
                    if slot<drawn {
                        let value=document[slot][field];let mut with=state;with[slot][field]=Some(value);
                        candidates.push(Place{score:(mass(&with)/all).ln(),slot,kept:false,marked:marked(slot,field),item:(slot,field,value)});
                    }
                }
            }}
            let Selection{chosen,empty}=select_places(candidates,places,lower,drawn,upper.unwrap_or(SLOTS),2,marked);
            let mut next:State=[[None;2];SLOTS];
            for place in chosen {let (slot,field,value)=place.item;next[slot][field]=Some(value);}
            if let Some((slot,fields))=empty {for field in fields {next[slot][field]=Some(0);}}
            state=next;
        }
        let upper=(0..SLOTS).find(|&slot|state[slot].contains(&Some(0))).unwrap_or(SLOTS);
        let complete:Document=std::array::from_fn(|slot|if slot>=upper {[0,0]} else {
            std::array::from_fn(|field|state[slot][field].expect("the last call reveals every field below the count"))});
        histogram[documents.iter().position(|document|*document==complete).expect("the reverse ends on a possible document")]+=1;
    }
    let z=|observed:usize,p:f64|(observed as f64-samples as f64*p)/(samples as f64*p*(1.0-p)).sqrt();
    let worst=histogram.iter().zip(&law).map(|(&observed,&p)|z(observed,p).abs()).fold(0.0,f64::max);
    let mut counts=Vec::new();
    for c in 0..=SLOTS {
        let p:f64=documents.iter().zip(&law).filter(|(document,_)|count(document)==c).map(|(_,p)|p).sum();
        let observed:usize=documents.iter().zip(&histogram).filter(|(document,_)|count(document)==c).map(|(_,n)|n).sum();
        counts.push((c,p,observed as f64/samples as f64,z(observed,p)));
    }
    eprintln!("selected places: worst document |z| {worst:.2}; count (c, law, drawn, z): {counts:?}");
    for (c,p,drawn,z) in counts {assert!(z.abs()<4.0,"count {c}: drawn {drawn} against probability {p} (z {z:.2})");}
}

/// Whether `document` agrees with every revealed field of the toy state.
fn mass_agrees<const SLOTS:usize>(state:&[[Option<usize>;2];SLOTS],document:&[[usize;2];SLOTS])->bool {
    (0..SLOTS).all(|slot|(0..2).all(|field|state[slot][field].is_none_or(|value|value==document[slot][field])))
}

/// T4 (design §D5): training's first pass and an extraction call read the soft mask through one
/// function (`CountedFrame::pass`, then `CountedFrame::soft_mask`). One x_j built the training way
/// (a complete document with reveal flags) and the extraction way (field reveals into the hidden
/// state) is the same state, and its soft mask, as training keeps it for its second pass and as
/// extraction carries it to the next call, agrees bit for bit.
#[test]
fn training_first_pass_and_extraction_read_one_soft_mask_cube_cpu() {
    let device=Device::cpu();
    let (head,layout,context)=fixture(&device);
    let relations=relation_vectors(&device);
    let source=SetSource{layout:&layout.host,source:&context,allowed:vec![(0,0,vec![0,1]),(1,0,vec![0,1])],
        labels:LABELS,no_relation:NO_RELATION,device:device.clone()};
    let mut cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let keys=vec![vec![101u64],vec![202u64]];let seed=17;
    let counts=keys.iter().map(|row|vec![DocumentCount::new(CAPACITY,vec![0.25;WIDTH],2,row[0])]).collect::<Vec<_>>();
    let sets=source.sets(vec![vec![SetSize{size:CAPACITY,rows:0}];2]).unwrap();
    let hidden=sets.hidden_state(&source).unwrap();
    let frame=head.step(&sets.plan,&sets.slots,&cache,&sets.context,&relations,&sets.domains,&hidden,&sets.reference,None).unwrap();
    let network=CountNetwork::initial(WIDTH,frame.prepared().root_states(),5);
    let counted=CountedFrame::new(frame,&sets,&hidden,&counts,&network).unwrap();
    // A complete document with two positive slots from the all-hidden circuit stands for the gold.
    let draws=count_draws(&counted.posteriors,&counts,seed,0).unwrap().iter().map(|row|vec![(row[0].0,2)]).collect::<Vec<_>>();
    let clean=counted.frame.sample_clean_counted(&sets.reference,&draws,&keys,&sets.logical_ids,seed,0).unwrap();
    let reveal=(0..sets.owners()).map(|owner|std::array::from_fn(|field|clean[owner].is_some()&&(sets.logical_ids[owner]+field)%2==0))
        .collect::<Vec<[bool;5]>>();
    let training=MaskedState::revealed(&sets.plan,&sets.domains,&sets.reference,LABELS,NO_RELATION,&clean,&reveal).unwrap();
    let mut extraction=hidden.clone();
    for (owner,assignment) in clean.iter().enumerate() {if let Some(assignment)=assignment {
        let values=extraction.canonical_assignment(owner,assignment).unwrap();
        for field in (0..5).filter(|&field|reveal[owner][field]) {extraction.reveal(owner,field,values[field]).unwrap();}
    }}
    assert!(training.revealed_indices().iter().flatten().any(Option::is_some),"x_j reveals fields");
    assert_eq!(training.revealed_indices(),extraction.revealed_indices(),"one x_j both ways");
    assert_eq!(training.rows(),extraction.rows());
    let pool=GpuCandidatePool::new(&sets.plan,NO_RELATION,&device);
    let (training_sets,training,_)=sets.on_state_rows(&source,&training,&pool).unwrap();
    let (extraction_sets,extraction,_)=sets.on_state_rows(&source,&extraction,&pool).unwrap();
    assert_eq!(training_sets.sizes,extraction_sets.sizes);
    let mut soft_mask=|sets:&SlotSets,state:&MaskedState|{cache.reset_slot_metadata();
        CountedFrame::pass(&head,&cache,&relations,sets,state,&counts,&network,None).unwrap().soft_mask(sets,state).unwrap()};
    let keep=training.rows().to_vec();
    assert!(keep.contains(&true),"x_j has rows");
    let first=soft_mask(&training_sets,&training).kept(&keep);
    let carried=extraction_sets.carried_soft_mask(&soft_mask(&extraction_sets,&extraction),&extraction_sets).kept(&keep);
    let bits=|mask:&SoftMask|{
        let mut values=[mask.relation.clone().reshape([-1]),mask.entropy.clone().reshape([-1]),mask.byte.clone().reshape([-1])].to_vec();
        values.extend(mask.token.iter().map(|token|token.clone().reshape([-1])));
        values.into_iter().flat_map(|value|value.to_data().try_to_vec_as::<f32>().unwrap()).map(f32::to_bits).collect::<Vec<_>>()
    };
    assert_eq!(first.present,carried.present);
    assert_eq!(bits(&first),bits(&carried),"training's first pass and extraction's call give one soft mask");
}

#[test]
fn reverse_calls_reveal_possible_states_and_end_complete_cube_cpu() {reverse_calls_case(&Device::cpu());}

#[cfg(feature="cuda")]
#[test]
#[ignore="soft-masked reverse calls on CUDA; requires DRE_TEST_GPU=1"]
fn reverse_calls_reveal_possible_states_and_end_complete_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    reverse_calls_case(&dre_core::gpu_device());
}

fn reverse_calls_case(device:&Device) {
    let device=device.clone();
    let (head,layout,context)=fixture(&device);
    let relations=relation_vectors(&device);
    let source=SetSource{layout:&layout.host,source:&context,allowed:vec![(0,0,vec![0,1]),(1,0,vec![0,1])],
        labels:LABELS,no_relation:NO_RELATION,device:device.clone()};
    let mut cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let keys=vec![vec![101u64],vec![202u64]];let seed=17;
    let counts=keys.iter().map(|row|vec![DocumentCount::new(CAPACITY,vec![0.25;WIDTH],2,row[0])]).collect::<Vec<_>>();
    let mut sets=source.sets(vec![vec![SetSize{size:1,rows:0}];2]).unwrap();
    let mut state=sets.hidden_state(&source).unwrap();
    let mut pool=GpuCandidatePool::new(&sets.plan,NO_RELATION,&device);
    let mut network=None;
    let mut counted_frame=|sets:&SlotSets,state:&MaskedState,cache:&mut dre_relations::TripletSourceCache|{
        cache.reset_slot_metadata();
        let frame=head.step(&sets.plan,&sets.slots,cache,&sets.context,&relations,&sets.domains,state,&sets.reference,None).unwrap();
        let network=network.get_or_insert_with(||CountNetwork::initial(WIDTH,frame.prepared().root_states(),5));
        CountedFrame::new(frame,sets,state,&counts,network).unwrap()
    };
    let mut revealed_total=0;let mut remasked=vec![vec![Remasked::new()];2];
    for call in 0..TRIPLET_STEPS {
        let mut counted=counted_frame(&sets,&state,&mut cache);
        for (row,posterior) in counted.posteriors.iter().enumerate() {
            assert!(posterior[0].log_mass.is_finite(),"call {call} row {row}: the state is jointly possible under the circuit");
            let mass=posterior[0].counts();
            assert_eq!(mass.len(),CAPACITY+1);
            assert!((mass.iter().sum::<f64>()-1.0).abs()<1e-9,"row {row}: count law sums to one");
        }
        let draws=count_draws(&counted.posteriors,&counts,seed,call).unwrap();
        let minimum=draws.iter().map(|row|vec![row[0].1]).collect::<Vec<_>>();
        if let Some(sizes)=extended_sizes(&sets,&minimum) {
            (sets,state,pool)=sets.moved(&source,sizes,&state,&pool).unwrap();
            counted=counted_frame(&sets,&state,&mut cache);
        }
        for row in 0..2 {assert!(sets.sizes[row][0].size>=draws[row][0].1,"phase 2 holds every slot below C*");}
        let mask=counted.soft_mask(&sets,&state).unwrap();
        let before=state.revealed_indices().to_vec();
        let (next,next_state,next_pool,reveals)=reverse_call(&counted,&sets,&state,&pool,&counts,&draws,&keys,seed,call,&source,&mut remasked).unwrap();
        let values=|tensor:Tensor<3>|tensor.to_data().try_to_vec_as::<f32>().unwrap();
        let carried=next_state.soft_mask().expect("the next call reads this call's soft mask");
        let (read,got)=(values(mask.relation.clone()),values(carried.relation.clone()));
        for row in 0..2 {
            let (lower,upper)=next_state.count_limits(row,0);
            assert_eq!(reveals[row][0].limits,(lower,upper));
            if let Some(upper)=upper {assert_eq!(next.sizes[row][0].size,upper+1,"the set ends at the count's upper limit");}
            assert_eq!(next.document_owners(row,0).filter(|&owner|next_state.rows()[owner]).count(),next.sizes[row][0].rows,
                "the set's rows are the state's rows");
            let newly=next.document_owners(row,0).enumerate().map(|(slot,owner)|{
                let old=sets.owner(row,0,slot).map_or([None;5],|old|before[old]);
                (0..5).filter(|&field|next_state.revealed_indices()[owner][field].is_some()&&old[field].is_none()).count()
            }).sum::<usize>();
            assert_eq!(newly,reveals[row][0].revealed,"row {row}: every new reveal is counted");
            let count=|values:&[[Option<usize>;5]],owners:std::ops::Range<usize>|values[owners].iter().flatten().filter(|value|value.is_some()).count();
            let reveal=reveals[row][0];
            // T6 with re-masking: n = revealed + Bernoulli(1/j) marks places, filled only with
            // fields that stay, unless the candidates run out.
            let places=count(&before,sets.document_owners(row,0))+reveal.marked;
            assert_eq!(count(next_state.revealed_indices(),next.document_owners(row,0))+reveal.unfilled,places,
                "row {row} call {call}: the revealed count follows the masked law");
            let lost=next.document_owners(row,0).enumerate().map(|(slot,owner)|sets.owner(row,0,slot).map_or(0,|old|
                (0..5).filter(|&field|before[old][field].is_some()&&next_state.revealed_indices()[owner][field].is_none()).count())).sum::<usize>();
            assert_eq!(lost,reveal.remasked,"row {row}: every re-masked field is counted");
            // X̂'s EMPTY region: the marked fields of one slot, the new upper limit.
            let region=(draws[row][0].1..sets.sizes[row][0].size).filter_map(|slot|next.owner(row,0,slot).map(|owner|(slot,owner)))
                .filter(|&(slot,owner)|(0..5).any(|field|next_state.revealed_indices()[owner][field].is_some()
                    &&sets.owner(row,0,slot).is_none_or(|old|before[old][field].is_none()))).map(|(slot,_)|slot).collect::<Vec<_>>();
            assert!(region.len()<=1&&region.iter().all(|&slot|upper==Some(slot)),"row {row} call {call}: EMPTY revealed at slots {region:?}, upper {upper:?}");
            revealed_total+=newly;
            for slot in 0..next.sizes[row][0].size {
                let owner=next.owner(row,0,slot).unwrap();
                assert_eq!(next.logical_ids[owner],slot);
                let Some(old)=sets.owner(row,0,slot) else {assert!(!carried.present[owner],"a slot new to the set has no soft mask");continue};
                for field in 0..5 {if let (Some(value),Some(now))=(before[old][field],next_state.revealed_indices()[owner][field]) {
                    assert_eq!(now,value,"a revealed value changes only by being re-masked and drawn again");
                }}
                let got=&got[owner*LABELS..][..LABELS];
                assert_eq!(got,&read[old*LABELS..][..LABELS],"a carried slot reads this call's marginals");
                let below=state.count_limits(row,0).1.is_none_or(|upper|slot<upper);
                assert_eq!(carried.present[owner],below,"call {call} row {row} slot {slot}: a soft mask exactly below the call's upper count limit");
                if below {
                    assert!((got.iter().sum::<f32>()-1.0).abs()<1e-5,"call {call} row {row} slot {slot}: relation marginals including EMPTY sum to one: {got:?}");
                }
            }
        }
        if call+1==TRIPLET_STEPS {
            // j = 1 reveals every field left: each document is the complete drawn document, its
            // count fixed at C* by the revealed relations.
            for row in 0..2 {
                let (lower,upper)=next_state.count_limits(row,0);
                assert_eq!((lower,upper.unwrap_or(CAPACITY)),(draws[row][0].1,draws[row][0].1),"row {row}: the count is revealed");
                for slot in 0..lower {
                    let owner=next.owner(row,0,slot).unwrap();
                    assert!(next_state.revealed_indices()[owner].iter().all(Option::is_some),"row {row} slot {slot} is complete");
                }
            }
        }
        (sets,state,pool)=(next,next_state,next_pool);
    }
    assert!(revealed_total>0,"the calls revealed fields");
}

/// Phase-2 slots join without a row and leave the readout of the existing slots unchanged, so the
/// count drawn on the call-one frame and the event measured again on the extended frame agree in
/// exact arithmetic; only the batch shape, hence float rounding, differs.
#[test]
fn phase_two_slots_leave_the_existing_readout_unchanged_cube_cpu() {
    let device=Device::cpu();
    let (head,layout,context)=fixture(&device);
    let relations=relation_vectors(&device);
    let source=SetSource{layout:&layout.host,source:&context,allowed:vec![(0,0,vec![0,1]),(1,0,vec![0,1])],
        labels:LABELS,no_relation:NO_RELATION,device:device.clone()};
    let mut cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let sets=source.sets(vec![vec![SetSize{size:1,rows:0}];2]).unwrap();
    let state=sets.hidden_state(&source).unwrap();
    let pool=GpuCandidatePool::new(&sets.plan,NO_RELATION,&device);
    let step=|sets:&SlotSets,state:&MaskedState,cache:&dre_relations::TripletSourceCache|head.step(&sets.plan,&sets.slots,cache,
        &sets.context,&relations,&sets.domains,state,&sets.reference,None).unwrap();
    let slot_zero=|sets:&SlotSets,frame:&TripletStep|{
        let [_,queries,width]=frame.hidden.dims();let owner=sets.owner(0,0,0).unwrap();
        let values=frame.hidden.to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(owner/queries,0);values[owner*width..(owner+1)*width].to_vec()
    };
    let before=slot_zero(&sets,&step(&sets,&state,&cache));
    let sizes=extended_sizes(&sets,&[vec![CAPACITY],vec![0]]).expect("document 0 grows to the drawn count");
    let (extended,extended_state,_)=sets.moved(&source,sizes,&state,&pool).unwrap();
    cache.reset_slot_metadata();
    assert!(sets.sizes[0][0].size<CAPACITY&&extended.sizes[0][0]==SetSize{size:CAPACITY,..sets.sizes[0][0]},"only slots above the set join");
    let after=slot_zero(&extended,&step(&extended,&extended_state,&cache));
    let change=before.iter().zip(&after).map(|(a,b)|(a-b).abs()).fold(0.0f32,f32::max);
    assert!(change<=1e-6,"slot 0 moved when phase-2 slots joined: max change {change}");
}

/// After phase two a call's count inputs and law are read on the extended frame it reads slot
/// factors from, and that law equals the call-one law up to float rounding.
#[test]
fn phase_two_reads_the_count_law_on_the_extended_frame_cube_cpu() {
    let device=Device::cpu();
    let (head,layout,context)=fixture(&device);
    let relations=relation_vectors(&device);
    let source=SetSource{layout:&layout.host,source:&context,allowed:vec![(0,0,vec![0,1]),(1,0,vec![0,1])],
        labels:LABELS,no_relation:NO_RELATION,device:device.clone()};
    let mut cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let counts=[101u64,202].map(|key|vec![DocumentCount::new(CAPACITY,vec![0.25;WIDTH],2,key)]).to_vec();
    let sets=source.sets(vec![vec![SetSize{size:1,rows:0}];2]).unwrap();
    let state=sets.hidden_state(&source).unwrap();
    let pool=GpuCandidatePool::new(&sets.plan,NO_RELATION,&device);
    let step=|sets:&SlotSets,state:&MaskedState,cache:&dre_relations::TripletSourceCache|head.step(&sets.plan,&sets.slots,cache,
        &sets.context,&relations,&sets.domains,state,&sets.reference,None).unwrap();
    let frame=step(&sets,&state,&cache);
    let network=CountNetwork::initial(WIDTH,frame.prepared().root_states(),5);
    let first=CountedFrame::new(frame,&sets,&state,&counts,&network).unwrap();
    let sizes=extended_sizes(&sets,&[vec![CAPACITY],vec![0]]).expect("document 0 grows to the drawn count");
    let (extended,extended_state,_)=sets.moved(&source,sizes,&state,&pool).unwrap();
    cache.reset_slot_metadata();
    let frame=step(&extended,&extended_state,&cache);
    let expected=count_inputs(&frame,&extended,&extended_state,&counts,&network).unwrap();
    let counted=CountedFrame::new(frame,&extended,&extended_state,&counts,&network).unwrap();
    assert_eq!(counted.inputs,expected,"the inputs are the extended frame's");
    for row in 0..2 {
        let inputs=&counted.inputs[row][0];
        assert_eq!(counted.posteriors[row][0],inputs.posterior(&CountEvent::unconstrained(inputs.capacity())),"the law is the extended inputs' law");
        for (a,b) in counted.posteriors[row][0].counts().iter().zip(first.posteriors[row][0].counts()) {
            assert!((a-b).abs()<=1e-6,"row {row}: phase-two slots moved the count law: {a} against {b}");
        }
    }
    let view=counted.view(&extended).unwrap();
    assert_eq!(view.hidden.dims()[1],counted.frame.hidden.dims()[1],"the view is the extended frame's");
}
