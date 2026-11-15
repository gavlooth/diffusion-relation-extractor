use super::*;
use dre_core::{BatchLayout,DocumentLayout};

fn ints<const D:usize>(tensor:Tensor<D,Int>)->Vec<i64> {
    tensor.to_data().try_to_vec_as::<i64>().unwrap()
}
fn gpu()->Device {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    dre_core::gpu_device()
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn metadata_inclusive_scan_boundaries_strides_and_signed_values_gpu() {
    let device=gpu();
    // 65,537 crosses the recursive block-total boundary; the million-row case
    // exercises the same linear-work hierarchy used by production inventories.
    for n in [0usize,1,31,32,255,256,257,513,65_537,1_048_579] {
        for signed in [false,true] {
            let values=(0..n).map(|i|if signed {(i%13) as i32-6}else{i32::from(i%5!=1)}).collect::<Vec<_>>();
            let mut sum=0i64;
            let expected=values.iter().map(|&value|{sum+=value as i64;sum}).collect::<Vec<_>>();
            for strided in [false,true] {
                let input=if strided&&n>0 {
                    let backing=values.iter().flat_map(|&value|[value,0x5a5a5a5a]).collect::<Vec<_>>();
                    int(backing,[2*n],&device).slice([burn::tensor::Slice::new(0,Some((2*n) as isize),2)])
                }else{int(values.clone(),[n],&device)};
                assert_eq!(ints(inclusive_scan(input)),expected,"length={n}, signed={signed}, strided={strided}");
            }
        }
    }
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn metadata_unique_scatter_skips_invalid_and_preserves_permutations_gpu() {
    let device=gpu();
    for n in [0usize,1,127,128,129,257] {
        let destinations=(0..n).map(|i|(n-1-i) as i32).collect::<Vec<_>>();
        let values=(0..n).map(|i|i as i32*3-19).collect::<Vec<_>>();
        let expected=values.iter().rev().map(|&v|v as i64).collect::<Vec<_>>();
        assert_eq!(ints(unique_int_scatter(int(destinations,[n],&device),int(values,[n],&device),n,-91)),expected);
    }
    let n=513;let length=37;
    let live=(0..n).map(|i|i%113==1).collect::<Vec<_>>();
    let destinations=(0..n).map(|i|if live[i] {(i/113) as i32}else if i%2==0 {-17}else{i32::MAX}).collect::<Vec<_>>();
    let values=(0..n).map(|i|if live[i] {i as i32*3-11}else{i32::MIN}).collect::<Vec<_>>();
    let mut expected=vec![-7i64;length];
    for i in 0..n {if live[i] {expected[destinations[i] as usize]=values[i] as i64;}}
    let indices=int(destinations,[n],&device);let values=int(values,[n],&device);
    assert_eq!(ints(masked_unique_scatter(indices.clone(),values.clone(),boolean(live,[n],&device),length,-7)),expected);
    assert_eq!(ints(masked_unique_scatter(indices.clone(),values.clone(),boolean(vec![false;n],[n],&device),length,13)),vec![13;length]);
    assert!(ints(masked_unique_scatter(indices,values,boolean(vec![false;n],[n],&device),0,0)).is_empty());
    assert_eq!(ints(unique_int_scatter(int(vec![2,0],[2],&device),int(vec![17,-4],[2],&device),4,9)),vec![-4,9,17,9]);
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn compact_indices_boundaries_and_gather_gradients_gpu() {
    let device=gpu();
    for (groups,width) in [(0,0),(0,7),(4,0),(1,1),(3,161),(4,257)] {
        for empty in [false,true] {
            let mask=(0..groups*width).map(|i|!empty&&(i%7==0||i%11==3)).collect::<Vec<_>>();
            let expected=mask.iter().enumerate().filter_map(|(i,&live)|live.then_some(i as i64)).collect::<Vec<_>>();
            let mut offsets=vec![0i64];
            for row in mask.chunks(width.max(1)) {offsets.push(offsets.last().unwrap()+row.iter().filter(|&&v|v).count() as i64);}
            if width==0 {offsets=vec![0;groups+1];}
            let live=boolean(mask,[groups,width],&device);
            let selected=CompactIndices::from_mask(live.clone());
            assert_eq!(selected.count,expected.len());
            assert_eq!(ints(selected.indices),expected);
            assert_eq!(ints(selected.group_offsets),offsets);
            let allocated=groups*width;
            let prefix=if allocated==0 {Tensor::<1,Int>::zeros([0],&device)}else{
                live.clone().reshape([allocated]).int().cumsum(0)
            };
            let reused=CompactIndices::from_prefix(live.clone(),prefix.clone());
            assert_eq!(reused.count,expected.len());
            assert_eq!(ints(reused.indices),expected);
            assert_eq!(ints(reused.group_offsets),offsets);
        }
    }
    let device=device.autodiff();
    let mask=vec![true,false,true,false,false,true,false,true];
    let selected=CompactIndices::from_mask(boolean(mask.clone(),[2,4],&device));
    let source=float(vec![0.2,f32::NAN,-0.3,f32::NAN,f32::NAN,0.5,f32::NAN,-0.7],[8],&device).require_grad();
    let weights=float(vec![1.0,-2.0,3.0,-4.0],[4],&device);
    let loss=(source.clone().select(0,selected.indices)*weights).sum();
    assert!((loss.clone().inner().to_data().try_to_vec_as::<f32>().unwrap()[0]-5.1).abs()<1e-6);
    let gradient=source.grad(&loss.backward()).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
    assert_eq!(gradient,vec![1.0,0.0,-2.0,0.0,0.0,3.0,0.0,-4.0]);
}

#[test]
#[ignore = "Device regression; requires DRE_TEST_GPU=1"]
fn compact_pool_preserves_all_160_proposals_across_the_current_grid_gpu() {
    let device=gpu();
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2,2],2),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1],vec![2]]).unwrap();
    let mut pool=GpuCandidatePool::new(&plan,0,&device);
    let owners=pool.owners();assert_eq!(owners,4);
    let mut base=0;
    for step in 0..TRIPLET_STEPS {
        let draws=crate::triplet_head::output_draws(step);
        let mut coordinates=Vec::new();let mut raw=Vec::new();let mut valid=Vec::new();
        for owner in 0..owners {for draw in 0..draws {
            let id=base+draw;
            coordinates.extend([1,0,0,1,1]);
            let start=(1i64<<40)+id as i64*4;
            raw.extend([start,start+1,start+2,start+3]);
            valid.push(owner!=1);
        }}
        pool.append(GpuTupleProposals {
            coordinates:int(coordinates,[owners,draws,5],&device),
            byte_offsets:Tensor::zeros([owners,draws,4],&device),
            raw_spans:Tensor::from_data(TensorData::new(raw,[owners,draws,4]),(&device,burn::tensor::DType::I64)),
            valid:boolean(valid,[owners,draws],&device),
            rejection_reasons:Tensor::zeros([owners,draws],&device),
        });
        base+=draws;
    }
    let records=pool.compact();let capacity=1+crate::triplet_head::OUTPUT_DRAWS;
    assert_eq!(capacity,161);assert_eq!(records.count,3*capacity);
    assert_eq!(ints(records.group_offsets.clone()),vec![0,161,161,322,483]);
    let expected=[0usize,2,3].into_iter().flat_map(|owner|(0..capacity).map(move |column|(owner*capacity+column) as i64)).collect::<Vec<_>>();
    assert_eq!(ints(records.stable_ids.clone()),expected);
    let materialized=records.materialize(0).unwrap();
    for owner in [0,2,3] {
        let candidates=materialized.iter().filter(|(id,_)|*id==owner).map(|(_,candidate)|candidate).collect::<Vec<_>>();
        assert_eq!(candidates.len(),161);
        assert_eq!(candidates[0].value,TripletValue::Empty);
        for (index,candidate) in candidates[1..].iter().enumerate() {
            let start=(1usize<<40)+index*4;
            assert_eq!(candidate.value,TripletValue::Fact{subject:RawSpan{start,end:start+1},relation:1,object:RawSpan{start:start+2,end:start+3}});
        }
    }
}

fn records(values:&[(usize,usize,i64)],owners:usize,device:&Device)->GpuCompactRecords {
    let n=values.len();let mut coordinates=Vec::new();let mut raw=Vec::new();let mut counts=vec![0i32;owners];
    for &(owner,relation,start) in values {
        counts[owner]+=1;coordinates.extend([relation as i32,0,0,1,1]);
        raw.extend(if relation==0 {[0;4]}else{[start,start+1,start+2,start+3]});
    }
    let mut offsets=vec![0i32];for count in counts {offsets.push(offsets.last().unwrap()+count);}
    GpuCompactRecords {
        owner_ids:int(values.iter().map(|v|v.0 as i32).collect(),[n],device),
        stable_ids:Tensor::<1,Int>::arange(0..n as i64,device),
        coordinates:int(coordinates,[n,5],device),byte_offsets:Tensor::zeros([n,4],device),
        raw_spans:Tensor::from_data(TensorData::new(raw,[n,4]),(device,burn::tensor::DType::I64)),
        feature_tokens:Tensor::zeros([n,4],device),
        feature_bytes:Tensor::<2,Int>::zeros([n,4],device).cast(burn::tensor::IntDType::I64),
        group_offsets:int(offsets,[owners+1],device),count:n,
    }
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn compact_record_union_keeps_wide_raw_identity_and_owner_empty_gpu() {
    let device=gpu();let a=1i64<<40;
    let pool=records(&[(0,0,0),(0,1,a),(2,0,0),(2,1,a+8)],3,&device);
    let extra=records(&[(0,1,a),(0,1,a+1),(1,0,0),(2,1,a+8),(2,1,a+16)],3,&device);
    let (union,pool_inverse,extra_inverse)=pool.union(&extra);
    assert_eq!(union.count,7);
    assert_eq!(ints(union.group_offsets.clone()),vec![0,3,4,7]);
    assert_eq!(ints(union.owner_ids.clone()),vec![0,0,0,1,2,2,2]);
    assert_eq!(ints(pool_inverse),vec![0,1,4,5]);
    assert_eq!(ints(extra_inverse),vec![1,2,3,5,6]);
    assert_eq!(ints(union.coordinates.clone().slice([0..7,0..1]).reshape([7])),vec![0,1,1,0,0,1,1]);
    assert_eq!(ints(union.raw_spans.clone().slice([0..7,0..1]).reshape([7])),vec![0,a,a+1,0,0,a+8,a+16]);
    let empty=records(&[],3,&device);
    let (deduplicated,empty_inverse,inverse)=empty.union(&extra);
    assert_eq!(deduplicated.count,extra.count);assert!(ints(empty_inverse).is_empty());
    assert_eq!(ints(inverse),vec![0,1,2,3,4]);
    let (empty,_,_)=empty.union(&records(&[],3,&device));assert_eq!(empty.count,0);
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn compact_pool_duplicates_keep_first_logical_alias_gpu() {
    let device=gpu();let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();
    let mut pool=GpuCandidatePool::new(&plan,0,&device);
    let proposals=|tokens:Vec<i32>|GpuTupleProposals {
        coordinates:int(tokens,[1,3,5],&device),byte_offsets:Tensor::zeros([1,3,4],&device),
        raw_spans:Tensor::from_data(TensorData::new(vec![0i64,1,2,3,0,1,2,3,0,0,0,0],[1,3,4]),(&device,burn::tensor::DType::I64)),
        valid:boolean(vec![true,true,true],[1,3],&device),
        rejection_reasons:Tensor::zeros([1,3],&device),
    };
    pool.append(proposals(vec![1,0,0,1,1,1,1,1,0,0,0,0,0,0,0]));
    pool.append(proposals(vec![1,1,1,0,0,1,0,0,1,1,0,0,0,0,0]));
    let compact=pool.compact();assert_eq!(compact.count,2);
    assert_eq!(ints(compact.stable_ids.clone()),vec![0,1]);
    assert_eq!(ints(compact.coordinates),vec![0,0,0,0,0,1,0,0,1,1]);
}
