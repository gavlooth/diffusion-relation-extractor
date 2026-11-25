//! Held-row laws swept together equal the same laws taken one row at a time.
use super::*;
use crate::chain_oracle::Toy;

#[allow(deprecated)]
fn device()->Device {Device::ndarray()}

/// Two different documents, one per row, sharing the intrinsic law; soft evidence on.
fn two_documents()->ChainCall {
    let device=device();
    let (a,b)=(Toy::random(41,3,4,2,3,2,true).call(&device),Toy::random(42,3,4,2,3,2,true).call(&device));
    let cat3=|x:&Tensor<3>,y:&Tensor<3>|Tensor::cat(vec![x.clone(),y.clone()],0);
    let mut call=Toy::random(41,3,4,2,3,2,true).call_repeated(&device,2);
    call.potentials=std::array::from_fn(|f|cat3(&a.potentials[f],&b.potentials[f]));
    call.tables=std::array::from_fn(|f|cat3(&a.tables[f],&b.tables[f]));
    call.gates=Tensor::cat(vec![a.gates.clone(),b.gates.clone()],0);
    call.initial_gates=Tensor::cat(vec![a.initial_gates.clone(),b.initial_gates.clone()],0);
    let (va,vb)=(a.virtual_evidence.unwrap(),b.virtual_evidence.unwrap());
    call.virtual_evidence=Some(VirtualEvidence{values:std::array::from_fn(|f|cat3(&va.values[f],&vb.values[f])),
        end:cat3(&va.end,&vb.end),byte_factors:None});
    call
}

/// The held law of one row: the whole call with that row's tensors replaced and its field hidden.
fn one_row(base:&ChainCall,held:&ChainCall,condition:&[ChainEvidence],field:usize,d:usize,s:usize)->(Tensor<3>,[Tensor<4>;4]) {
    let mut call=base.clone();let slice=[d..d+1,s..s+1];
    call.potentials[field]=call.potentials[field].clone().slice_assign(slice.clone(),held.potentials[field].clone().slice(slice.clone()));
    if field!=RELATION {
        let f=field-1;
        call.byte_log_probabilities[f]=call.byte_log_probabilities[f].clone().slice_assign(slice.clone(),
            held.byte_log_probabilities[f].clone().slice(slice.clone()));
    }
    let mut evidence=condition.to_vec();evidence[d].fields[s][field]=FieldEvidence::Hidden;
    let (_,relation,aliases)=call.posterior_aliases(&evidence,condition);
    (relation.slice(slice.clone()),aliases.map(|mass|mass.slice(slice.clone())))
}

fn values<const D:usize>(tensor:Tensor<D>)->Vec<f32> {tensor.into_data().try_to_vec_as::<f32>().unwrap()}

#[test]
fn held_rows_swept_together_equal_one_row_at_a_time_cpu(){
    let call=two_documents();
    let mut condition=vec![ChainEvidence::hidden(3),ChainEvidence::hidden(3)];
    condition[0].fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    condition[0].fields[1][1]=FieldEvidence::Values(vec![0]);
    condition[0].fields[1][RELATION]=FieldEvidence::Values(vec![2]);
    condition[1].fields[2][RELATION]=FieldEvidence::Values(vec![2]);
    condition[1].fields[0][3]=FieldEvidence::Values(vec![1]);
    condition[1].fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    let shift=|tensor:&Tensor<3>|tensor.clone()*0.7+0.2;
    let held=HeldRows{relation:shift(&call.potentials[RELATION]),endpoints:std::array::from_fn(|f|shift(&call.potentials[f+1])),
        byte_queries:std::array::from_fn(|_|Tensor::zeros([2,3,1],&device())),held:vec![vec![[false;CHAIN_FIELDS];3];2],byte_sums:None};
    for (field,rows) in [(RELATION,vec![(0,0),(1,2),(1,0)]),(1,vec![(0,1)]),(3,vec![(1,0)])] {
        let mut at=vec![vec![false;3];2];
        for &(d,s) in &rows {at[d][s]=true;}
        let base=call.without_autodiff().conditioned_bytes(&condition);
        let one=base.held_field(&held,field);
        // One copy per sweep, and all copies in one sweep (three relation rows sweep as four
        // copies, the last repeated).
        for group in [1,usize::MAX] {
            let (_,relation,aliases)=call.left_out_laws(&condition,field,&at,&held,group).unwrap();
            let (relation,aliases)=(values(relation),aliases.map(values));
            let r=base.potentials[RELATION].dims()[2];
            for d in 0..2 {for s in 0..3 {
                let at_row=|width:usize,values:&[f32]|values[(d*3+s)*width..(d*3+s+1)*width].to_vec();
                if !at[d][s] {
                    assert!(at_row(r,&relation).iter().all(|&v|v==0.0),"rows not requested stay zero");
                    continue;
                }
                let (expected_relation,expected_aliases)=one_row(&base,&one,&condition,field,d,s);
                for (actual,expected) in at_row(r,&relation).iter().zip(values(expected_relation)) {
                    assert!((actual-expected).abs()<1e-6,"relation law at ({d},{s}) field {field}: {actual} vs {expected}");
                }
                for (f,expected) in expected_aliases.into_iter().enumerate() {
                    let width=expected.dims()[2]*expected.dims()[3];
                    for (actual,expected) in at_row(width,&aliases[f]).iter().zip(values(expected)) {
                        assert!((actual-expected).abs()<1e-6,"alias law at ({d},{s}) field {field}: {actual} vs {expected}");
                    }
                }
            }}
        }
    }
}

/// `counts.len()` different documents padded to `queries` slots (document d has `counts[d]`).
fn documents(counts:&[usize],queries:usize,states:usize,width:usize,device:&Device)->ChainCall {
    let calls=(0..counts.len()).map(|d|Toy::random(100+d as u64,queries,states,2,3,width,true).call(device)).collect::<Vec<_>>();
    let cat3=|pick:&dyn Fn(&ChainCall)->Tensor<3>|Tensor::cat(calls.iter().map(pick).collect(),0);
    let mut call=Toy::random(100,queries,states,2,3,width,true).call_repeated(device,counts.len());
    call.potentials=std::array::from_fn(|f|cat3(&|c|c.potentials[f].clone()));
    call.tables=std::array::from_fn(|f|cat3(&|c|c.tables[f].clone()));
    call.gates=Tensor::cat(calls.iter().map(|c|c.gates.clone()).collect(),0);
    call.initial_gates=Tensor::cat(calls.iter().map(|c|c.initial_gates.clone()).collect(),0);
    call.virtual_evidence=Some(VirtualEvidence{values:std::array::from_fn(|f|cat3(&|c|c.virtual_evidence.as_ref().unwrap().values[f].clone())),
        end:cat3(&|c|c.virtual_evidence.as_ref().unwrap().end.clone()),byte_factors:None});
    call.counts=counts.to_vec();
    call.documents=counts.iter().enumerate().map(|(row,&count)|ChainDocument{row,source_document:0,slots:(0..count).collect()}).collect();
    call
}

/// Every real row of the documents held at `field`, swept as copies in one group (padded to a
/// power of two by repeating the last row): every law finite, and sampled rows equal to the
/// one-row law.
fn many_copies(counts:&[usize],queries:usize,states:usize,width:usize,field:usize,device:&Device) {
    let call=documents(counts,queries,states,width,device);
    let mut condition=counts.iter().map(|&count|ChainEvidence::hidden(count)).collect::<Vec<_>>();
    for evidence in &mut condition {if !evidence.fields.is_empty() {evidence.fields[0][RELATION]=FieldEvidence::Values(vec![1]);}}
    let shift=|tensor:&Tensor<3>|tensor.clone()*0.7+0.2;
    let held=HeldRows{relation:shift(&call.potentials[RELATION]),endpoints:std::array::from_fn(|f|shift(&call.potentials[f+1])),
        byte_queries:std::array::from_fn(|_|Tensor::zeros([counts.len(),queries,1],device)),
        held:vec![vec![[false;CHAIN_FIELDS];queries];counts.len()],byte_sums:None};
    let at=counts.iter().enumerate().map(|(d,&count)|(0..count).map(|s|!(s==0&&d%2==0&&field==RELATION&&count>1)).collect::<Vec<_>>()).collect::<Vec<_>>();
    let rows=at.iter().flatten().filter(|&&a|a).count();
    // All copies in one sweep, and groups of 256 and of 4 copies (the sweep's element budget).
    let per_copy=4*queries*width;
    let relation=[usize::MAX,per_copy*256,per_copy*4].map(|elements|{
        let (_,relation,_)=call.left_out_laws(&condition,field,&at,&held,elements).unwrap_or_else(|error|panic!("{rows} copies: {error}"));
        let relation=values(relation);
        assert!(relation.iter().all(|v|v.is_finite()),"{rows} copies, {elements} elements per sweep: nonfinite held law");
        relation
    });
    assert!(relation.iter().all(|values|values.iter().zip(&relation[0]).all(|(a,b)|(a-b).abs()<1e-5)),"{rows} copies: groupings differ");
    let relation=relation[0].clone();
    let base=call.without_autodiff().conditioned_bytes(&condition);
    let one=base.held_field(&held,field);
    let r=base.potentials[RELATION].dims()[2];
    let requested=at.iter().enumerate().flat_map(|(d,row)|row.iter().enumerate().filter(|(_,a)|**a).map(move |(s,_)|(d,s))).collect::<Vec<_>>();
    for &(d,s) in [requested.first(),requested.get(requested.len()/2),requested.last()].into_iter().flatten() {
        let (expected,_)=one_row(&base,&one,&condition,field,d,s);
        let actual=&relation[(d*queries+s)*r..(d*queries+s+1)*r];
        for (a,e) in actual.iter().zip(values(expected)) {assert!((a-e).abs()<1e-5,"{rows} copies, row ({d},{s}): {a} vs {e}");}
    }
}

/// One to 512 copies from 1, 2 and 8 documents with different slot counts, each swept in one
/// group and in groups of 256 and of 4 copies. `DRE_PROBE=documents,slots,states,width` adds
/// one case of that size (equal slot counts, relation field).
fn many_copy_cases(device:&Device) {
    for (counts,queries) in [(vec![1],1),(vec![2,1],2),(vec![8,3,5,1,8,2,7,4],8),(vec![8;16],8),(vec![8;32],8),(vec![8;64],8),
        (vec![38;8],38),(vec![38,20,38,5,38,38,12,38],38)] {
        for field in [RELATION,1] {many_copies(&counts,queries,4,3,field,device);}
    }
    if let Ok(probe)=std::env::var("DRE_PROBE") {
        let [documents,queries,states,width]=<[usize;4]>::try_from(probe.split(',').map(|x|x.parse().unwrap()).collect::<Vec<_>>()).unwrap();
        eprintln!("probe {documents} documents x {queries} slots, {states} states, width {width}");
        many_copies(&vec![queries;documents],queries,states,width,RELATION,device);
    }
}

#[test]
fn held_rows_of_many_copies_and_mixed_slot_counts_cpu(){many_copy_cases(&device());}

#[test]
fn held_rows_of_many_copies_and_mixed_slot_counts_gpu(){many_copy_cases(&dre_core::gpu_device());}
