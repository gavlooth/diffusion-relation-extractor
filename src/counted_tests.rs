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
        let mask=counted.soft_mask(&sets).unwrap();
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
            if !reveal.trimmed&&!reveal.beyond {
                // T6: n = revealed + Bernoulli(1/j) marks fields are revealed after the call.
                assert_eq!(count(next_state.revealed_indices(),next.document_owners(row,0)),
                    count(&before,sets.document_owners(row,0))+reveal.marked,"row {row} call {call}: the revealed count follows the masked law");
                let lost=next.document_owners(row,0).enumerate().map(|(slot,owner)|sets.owner(row,0,slot).map_or(0,|old|
                    (0..5).filter(|&field|before[old][field].is_some()&&next_state.revealed_indices()[owner][field].is_none()).count())).sum::<usize>();
                assert_eq!(lost,reveal.remasked,"row {row}: every re-masked field is counted");
            }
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
                assert!((got.iter().sum::<f32>()-1.0).abs()<1e-5,"relation marginals including EMPTY sum to one");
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
