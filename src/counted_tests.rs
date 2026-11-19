//! CPU checks of the H049 slot sets and the reverse call (design §23) on the cube CPU backend:
//! births and removals follow the revised count state, every materialised slot reaches the count's
//! time, rows above M stay at H, and documents of different set sizes share one padded batch.
use super::*;
use dre_core::BatchLayout;
use dre_relations::SourcePointerDocument;
use dre_relations::triplet_head::{TripletDenoiser,TripletDenoiserConfig,TRIPLET_STEPS};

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

#[test]
fn reverse_calls_open_and_close_slots_from_the_count_state_cube_cpu() {reverse_calls_case(&Device::cpu());}

#[cfg(feature="cuda")]
#[test]
#[ignore="H049 CUDA reverse call with births and removals; requires DRE_TEST_GPU=1"]
fn reverse_calls_open_and_close_slots_from_the_count_state_gpu() {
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
    let mut counts=keys.iter().map(|row|vec![DocumentCount::hidden(CAPACITY,vec![0.25;WIDTH],2,row[0]).unwrap()]).collect::<Vec<_>>();
    let mut sets=source.sets(counts.iter().map(|row|vec![SetSize::of(&row[0].state)]).collect()).unwrap();
    let mut state=sets.hidden_state(&source).unwrap();
    let mut pool=GpuCandidatePool::new(&sets.plan,NO_RELATION,&device);
    let step=|sets:&SlotSets,state:&FieldState,cache:&dre_relations::TripletSourceCache|head.step(&sets.plan,&sets.slots,cache,
        &sets.context,&relations,&sets.domains,state,&sets.reference,None).unwrap();
    let mut network=None;
    let mut totals=[Moves::default();2];
    for call in 0..TRIPLET_STEPS {
        let first=step(&sets,&state,&cache);
        let network=network.get_or_insert_with(||CountNetwork::initial(WIDTH,first.prepared().root_states(),5));
        // The count node's law on a padded batch (row sizes differ), then forced counts so that
        // document 0 alternates between every slot and none; at the last call it keeps two.
        let mut counted=CountedFrame::new(first,&sets,&counts,network).unwrap();
        let draws=count_draws(&counted.posteriors,&counts,seed).unwrap();
        for (row,posterior) in counted.posteriors.iter().enumerate() {
            let mass=posterior[0].counts();
            assert_eq!(mass.len(),CAPACITY+1);
            assert!((mass.iter().sum::<f64>()-1.0).abs()<1e-9,"row {row}: count law sums to one");
        }
        let last=counts[0][0].state.time()==1;
        let forced=[if last {2} else if call%2==0 {CAPACITY} else {0},if last {0} else {draws[1][0].1}];
        let choices=(0..2).map(|row|vec![Some((draws[row][0].0,forced[row]))]).collect::<Vec<_>>();
        let minimum=forced.iter().map(|&count|vec![count]).collect::<Vec<_>>();
        if let Some(sizes)=extended_sizes(&sets,&minimum) {
            (sets,state,pool)=sets.moved(&source,sizes,&state,&pool).unwrap();
            cache.reset_slot_metadata();counted=CountedFrame::new(step(&sets,&state,&cache),&sets,&counts,network).unwrap();
        }
        let frame=&counted.frame;
        for row in 0..2 {assert!(sets.sizes[row][0].size>=forced[row],"phase 2 holds every slot below C*");}
        let before=sets.sizes.clone();let times=counts.iter().map(|row|row[0].state.time()).collect::<Vec<_>>();
        // m̂ as training's detached pass and extraction both build it: the count view's circuit
        // marginals, carried to the next slot set by logical slot.
        let previous=PreviousCall::new(counted.view(&sets).unwrap().self_condition(),&sets);
        let (next,next_state,next_pool,moves)=reverse_call(frame,&sets,&state,&pool,&mut counts,&choices,&keys,seed,call,&source).unwrap();
        let values=|tensor:Tensor<3>|tensor.to_data().try_to_vec_as::<f32>().unwrap();
        let (read,carried)=(values(previous.condition.relation.clone()),values(previous.on(&next).relation));
        for row in 0..2 {for slot in 0..next.sizes[row][0].size {
            let got=&carried[next.owner(row,0,slot).unwrap()*LABELS..][..LABELS];
            if slot<before[row][0].size {
                assert_eq!(got,&read[sets.owner(row,0,slot).unwrap()*LABELS..][..LABELS],"a surviving slot reads its own marginals");
                assert!((got.iter().sum::<f32>()-1.0).abs()<1e-5,"relation marginals including EMPTY sum to one");
            } else {assert!(got.iter().all(|value|*value==0.0),"a newborn slot reads the zero input");}
        }}
        let noise=next_state.noise_indices();
        for row in 0..2 {
            let count=&counts[row][0].state;
            assert_eq!(count.time(),times[row]-1,"the count moves one call");
            let (previous,current)=(before[row][0].materialised,count.materialised());
            assert_eq!(moves[row][0],Moves{births:current.saturating_sub(previous),removals:previous.saturating_sub(current)});
            assert_eq!(next.sizes[row][0],SetSize::of(count),"the new set is the count state's materialised prefix");
            for slot in 0..next.sizes[row][0].size {
                let owner=next.owner(row,0,slot).unwrap();
                // Survivors and newborns bridge to the count's time; rows above M stay at H.
                let expected=if slot<current {count.time()} else {TRIPLET_STEPS};
                assert_eq!(noise[owner],expected,"row {row} slot {slot} at call {call}");
                assert_eq!(next.logical_ids[owner],slot);
            }
            totals[row].births+=moves[row][0].births;totals[row].removals+=moves[row][0].removals;
        }
        (sets,state,pool)=(next,next_state,next_pool);cache.reset_slot_metadata();
    }
    assert!(totals[0].births>0&&totals[0].removals>0,"document 0 opened and closed slots: {:?}",totals[0]);
    // At time 0 the count is clean: document 0 holds exactly its two drawn positive facts,
    // document 1 none (its single row is the M = 0 placeholder at H).
    assert_eq!(counts[0][0].state.time(),0);
    assert_eq!(sets.sizes[0][0],SetSize{size:2,materialised:2});
    assert_eq!(sets.sizes[1][0],SetSize{size:1,materialised:0});
    let [batch,queries,labels]=state.relation_log_z().dims();
    assert_eq!((batch,labels),(2,LABELS));
    let relation=state.relation_log_z().to_data().try_to_vec_as::<f32>().unwrap();
    for slot in 0..2 {
        let owner=sets.owner(0,0,slot).unwrap();
        let row=&relation[owner*LABELS..(owner+1)*LABELS];
        let label=(0..LABELS).max_by(|&a,&b|row[a].total_cmp(&row[b])).unwrap();
        assert_ne!(label,NO_RELATION,"slot {slot} below C* is a positive fact");
        assert!(row[label].abs()<1e-6,"slot {slot} is clean at time 0");
    }
    assert_eq!(queries,sets.plan.slots_per_row());
}

/// Phase-2 rows join hidden at H and leave the readout of the existing slots unchanged, so the count
/// drawn on the call-one frame and the observed event measured again on the extended frame (training's
/// log r) agree in exact arithmetic; only the batch shape, hence float rounding, differs.
#[test]
fn phase_two_rows_leave_the_prefix_readout_at_h_unchanged_cube_cpu() {
    let device=Device::cpu();
    let (head,layout,context)=fixture(&device);
    let relations=relation_vectors(&device);
    let source=SetSource{layout:&layout.host,source:&context,allowed:vec![(0,0,vec![0,1]),(1,0,vec![0,1])],
        labels:LABELS,no_relation:NO_RELATION,device:device.clone()};
    let mut cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let counts=[101u64,202].map(|key|DocumentCount::hidden(CAPACITY,vec![0.25;WIDTH],2,key).unwrap());
    let sets=source.sets(counts.iter().map(|count|vec![SetSize::of(&count.state)]).collect()).unwrap();
    let state=sets.hidden_state(&source).unwrap();
    let pool=GpuCandidatePool::new(&sets.plan,NO_RELATION,&device);
    let step=|sets:&SlotSets,state:&FieldState,cache:&dre_relations::TripletSourceCache|head.step(&sets.plan,&sets.slots,cache,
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
    assert!(sets.sizes[0][0].size<CAPACITY&&extended.sizes[0][0]==SetSize{size:CAPACITY,..sets.sizes[0][0]},"only rows above the set join");
    let after=slot_zero(&extended,&step(&extended,&extended_state,&cache));
    let change=before.iter().zip(&after).map(|(a,b)|(a-b).abs()).fold(0.0f32,f32::max);
    assert!(change<=1e-6,"slot 0 at H moved when phase-2 rows joined: max change {change}");
}

/// After phase two a call's count inputs and law are read on the extended frame it reads slot
/// factors from (review Medium 5), and that law equals the call-one law up to float rounding.
#[test]
fn phase_two_reads_the_count_law_on_the_extended_frame_cube_cpu() {
    let device=Device::cpu();
    let (head,layout,context)=fixture(&device);
    let relations=relation_vectors(&device);
    let source=SetSource{layout:&layout.host,source:&context,allowed:vec![(0,0,vec![0,1]),(1,0,vec![0,1])],
        labels:LABELS,no_relation:NO_RELATION,device:device.clone()};
    let mut cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let counts=[101u64,202].map(|key|vec![DocumentCount::hidden(CAPACITY,vec![0.25;WIDTH],2,key).unwrap()]).to_vec();
    let sets=source.sets(counts.iter().map(|row|vec![SetSize::of(&row[0].state)]).collect()).unwrap();
    let state=sets.hidden_state(&source).unwrap();
    let pool=GpuCandidatePool::new(&sets.plan,NO_RELATION,&device);
    let step=|sets:&SlotSets,state:&FieldState,cache:&dre_relations::TripletSourceCache|head.step(&sets.plan,&sets.slots,cache,
        &sets.context,&relations,&sets.domains,state,&sets.reference,None).unwrap();
    let frame=step(&sets,&state,&cache);
    let network=CountNetwork::initial(WIDTH,frame.prepared().root_states(),5);
    let first=CountedFrame::new(frame,&sets,&counts,&network).unwrap();
    let sizes=extended_sizes(&sets,&[vec![CAPACITY],vec![0]]).expect("document 0 grows to the drawn count");
    let (extended,extended_state,_)=sets.moved(&source,sizes,&state,&pool).unwrap();
    cache.reset_slot_metadata();
    let frame=step(&extended,&extended_state,&cache);
    let expected=count_inputs(&frame,&extended,&counts,&network).unwrap();
    let counted=CountedFrame::new(frame,&extended,&counts,&network).unwrap();
    assert_eq!(counted.inputs,expected,"the inputs are the extended frame's");
    for row in 0..2 {
        let inputs=&counted.inputs[row][0];
        assert_eq!(counted.posteriors[row][0],inputs.posterior(&CountEvent::unconstrained(inputs.capacity())),"the law is the extended inputs' law");
        for (a,b) in counted.posteriors[row][0].counts().iter().zip(first.posteriors[row][0].counts()) {
            assert!((a-b).abs()<=1e-6,"row {row}: phase-two rows moved the count law: {a} against {b}");
        }
    }
    let view=counted.view(&extended).unwrap();
    assert_eq!(view.hidden.dims()[1],counted.frame.hidden.dims()[1],"the view is the extended frame's");
}
