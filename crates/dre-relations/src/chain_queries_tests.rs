//! Held-row laws, each its slot alone between the base chain's messages, equal the same laws
//! taken from a whole-chain posterior one row at a time.
use super::*;
use crate::chain_oracle::Toy;
use crate::plan::float;

#[allow(deprecated)]
fn device()->Device {Device::ndarray()}

/// The held law of one row: the whole call with that row's tensors replaced and its field hidden,
/// from a posterior sweep over every slot.
fn one_row(base:&ChainCall,held:&ChainCall,condition:&[ChainEvidence],field:usize,d:usize,s:usize)->(Tensor<3>,[Tensor<4>;4]) {
    let mut call=base.clone();let slice=[d..d+1,s..s+1];
    call.potentials[field]=call.potentials[field].clone().slice_assign(slice.clone(),held.potentials[field].clone().slice(slice.clone()));
    if field!=RELATION {
        let f=field-1;
        if let Some(laws)=call.query_source.as_mut().and_then(|source|source.laws.as_mut()) {
            let held_laws=held.query_source.as_ref().and_then(|source|source.laws.as_ref()).unwrap();
            laws[f].query=laws[f].query.clone().slice_assign(slice.clone(),held_laws[f].query.clone().slice(slice.clone()));
        }else{
            call.byte_log_probabilities[f]=call.byte_log_probabilities[f].clone().slice_assign(slice.clone(),
                held.byte_log_probabilities[f].clone().slice(slice.clone()));
        }
    }
    let mut evidence=condition.to_vec();evidence[d].fields[s][field]=FieldEvidence::Hidden;
    let (_,relation,aliases)=call.log_posteriors_between(&evidence,condition,None,None);
    (relation.slice(slice.clone()).exp(),aliases.map(|mass|mass.slice(slice.clone()).exp()))
}

fn values<const D:usize>(tensor:Tensor<D>)->Vec<f32> {tensor.into_data().try_to_vec_as::<f32>().unwrap()}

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
        byte_factors:None});
    call.counts=counts.to_vec();
    call.documents=counts.iter().enumerate().map(|(row,&count)|ChainDocument{row,source_document:0,slots:(0..count).collect()}).collect();
    call
}

/// A fixed pattern of `[D,Q,T,C]` values.
fn pattern(dims:[usize;4],seed:f32,scale:f32,device:&Device)->Tensor<4> {
    float((0..dims.iter().product::<usize>()).map(|i|((i as f32)*0.618+seed).sin()*scale).collect(),dims,device)
}

/// `bytes` bytes per token: a byte law per (document, slot, token), and byte virtual evidence.
fn with_bytes(mut call:ChainCall,bytes:usize)->ChainCall {
    let device=call.gates.device();
    let dims=|f:usize|{let [d,q,t,_]=call.byte_log_probabilities[f].dims();[d,q,t,bytes]};
    let laws=std::array::from_fn(|f|burn::tensor::activation::log_softmax(pattern(dims(f),f as f32,1.5,&device),3));
    let factors=std::array::from_fn(|f|pattern(dims(f),3.0+f as f32,0.5,&device));
    call.byte_log_probabilities=laws;
    call.virtual_evidence.as_mut().unwrap().byte_factors=Some(crate::chain_circuit::ByteFactors::Dense(factors));
    call
}

fn point(token:usize,byte_offset:usize)->PointerEndpoint {PointerEndpoint{token,byte_offset}}

/// Shifted potentials as every field's held law.
fn held_rows(call:&ChainCall)->HeldRows {
    let [documents,queries,_]=call.potentials[0].dims();
    let shift=|tensor:&Tensor<3>|tensor.clone()*0.7+0.2;
    HeldRows{relation:shift(&call.potentials[RELATION]),endpoints:std::array::from_fn(|f|shift(&call.potentials[f+1])),
        byte_queries:std::array::from_fn(|_|Tensor::zeros([documents,queries,1],&call.gates.device())),
        held:vec![vec![[false;CHAIN_FIELDS];queries];documents],byte_sums:None}
}

// Dense reference for the held-row tests, including all endpoint tables.
impl ConditionPass {
    /// The held-row conditional law at each requested row and field (`at[d][s][f]`) of the
    /// condition, per field with requested rows. Remove precisely one observation; keep
    /// paired-mention and tuple constraints in the posterior.
    pub(crate) fn left_out_canonical_marginals(&self,at:&[Vec<[bool;CHAIN_FIELDS]>],held:&HeldRows,reference:&FieldReference)
        ->Result<Vec<(usize,CanonicalFieldMarginals)>,String>{
        let laws=self.left_out_laws(at,held,ChainCall::HELD_ROW_ELEMENTS)?;
        laws.into_iter().map(|(field,relation,aliases)|Ok((field,self.call.project_canonical(relation,aliases,reference)?))).collect()
    }

    fn dense_left_out_group_rows(&self,group_elements:usize)->usize {
        let base=&self.call;
        let (_,_,states)=base.dims();
        let byte_per_row=(0..4).map(|field|base.byte_dims(field)[2..].iter().product::<usize>()).sum::<usize>();
        let tables=base.tables.iter().map(|t|t.dims()[1..].iter().product::<usize>()).sum::<usize>();
        let available=group_elements.saturating_sub(tables);
        let edge_elements=query_edge_elements(&self.transfer,base.gates.dims()[2],states,true);
        let gated_row=self.transfer.groups*states;
        (available/(byte_per_row+edge_elements).max(1)).min(GATED_ELEMENTS/gated_row.max(1)).max(1)
    }

    fn visit_dense_left_out_chunks(&self,at:&[Vec<[bool;CHAIN_FIELDS]>],held:&HeldRows,largest:usize,
        mut visit:impl FnMut(usize,usize,&[usize],Tensor<1>,Tensor<3>,[Tensor<4>;4])->Result<(),String>)->Result<(),String>{
        let (base,condition)=(&self.call,&self.condition);
        if at.len()!=base.counts.len()||at.iter().zip(&base.counts).any(|(a,&n)|a.len()!=n){
            return Err("invalid held marginal row selection".into());
        }
        if !at.iter().flatten().any(|flags|flags.iter().any(|&selected|selected)) {return Ok(());}
        let start=&self.forward.relation_entry;
        let end=self.right();
        let bounds=|d:usize,group:&[usize]| {
            let pick=|messages:&[(Tensor<2>,Tensor<1>)]|(
                Tensor::cat(group.iter().map(|&slot|messages[slot].0.clone().narrow(0,d,1)).collect(),0),
                Tensor::cat(group.iter().map(|&slot|messages[slot].1.clone().narrow(0,d,1)).collect(),0),
            );
            Boundary{start:pick(start),end:pick(end)}
        };
        for field in 0..CHAIN_FIELDS {
            for (d,flags) in at.iter().enumerate() {
                let requested=flags.iter().enumerate().filter_map(|(s,flags)|flags[field].then_some(s)).collect::<Vec<_>>();
                for group in requested.chunks(1<<largest.ilog2()) {
                    let count=group.len().next_power_of_two();
                    let padded=group.iter().copied().chain(std::iter::repeat_n(*group.last().expect("nonempty chunk"),count-group.len()))
                        .collect::<Vec<_>>();
                    let lists=padded.iter().map(|&s|vec![s]).collect::<Vec<_>>();
                    let call=base.picked_slots(d,&lists,Some((held,field)));
                    let conditions=padded.iter().map(|&s|
                        picked_evidence(&condition[d],vec![condition[d].fields[s].clone()],&[s])).collect::<Vec<_>>();
                    let mut evidence=conditions.clone();
                    for row in &mut evidence {row.fields[0][field]=FieldEvidence::Hidden;}
                    let (z,p,a)=call.log_posteriors_between(&evidence,&conditions,Some(bounds(d,&padded)),Some(&self.transfer));
                    visit(field,d,group,z,p,a)?;
                }
            }
        }
        Ok(())
    }

    /// Per field with requested rows, the held-row relation and alias log laws of the condition in
    /// head layout, −∞ at rows not requested.
    ///
    /// A held row's law is its document's law with that one slot's field replaced by the held law
    /// and hidden. Every other slot is the condition's, so the messages entering the slot (after its
    /// transfer) and leaving it are this pass's: its forward sweep and `right` give them for every
    /// row, and each row's law is its slot alone between them. The rows of all fields are taken
    /// together as one-slot documents, at most `group_elements` byte-law elements of rows per pass.
    fn left_out_laws(&self,at:&[Vec<[bool;CHAIN_FIELDS]>],held:&HeldRows,group_elements:usize)
        ->Result<Vec<(usize,Tensor<3>,[Tensor<4>;4])>,String>{
        let base=&self.call;
        let device=base.gates.device();let (documents,slots,_)=base.dims();let r=base.potentials[0].dims()[2];
        let fields=(0..CHAIN_FIELDS).filter(|&f|at.iter().flatten().any(|flags|flags[f])).collect::<Vec<_>>();
        let none=|columns:usize|Tensor::<2>::full([documents*slots,columns],f32::NEG_INFINITY,&device);
        let mut laws=fields.iter().map(|&field|(field,none(r),
            std::array::from_fn::<_,4,_>(|f|{let [_,_,t,c]=base.byte_dims(f);none(t*c)})))
            .collect::<Vec<_>>();
        let mut checks=Vec::new();
        self.visit_dense_left_out_chunks(at,held,self.dense_left_out_group_rows(group_elements),|field,d,group,z,p,a|{
            let (_,relation,aliases)=laws.iter_mut().find(|(f,_,_)|*f==field).expect("law for each requested field");
            let count=p.dims()[0];
            checks.push(z);
            let target=int(group.iter().map(|&s|(d*slots+s) as i32).collect(),[group.len()],&device);
            *relation=relation.clone().select_assign(0,target.clone(),p.reshape([count,r]).slice([0..group.len()]),IndexingUpdateOp::Assign);
            for (out,mass) in aliases.iter_mut().zip(a) {
                let [_,_,t,c]=mass.dims();
                *out=out.clone().select_assign(0,target.clone(),mass.reshape([count,t*c]).slice([0..group.len()]),IndexingUpdateOp::Assign);
            }
            Ok(())
        })?;
        if !checks.is_empty()&&host(Tensor::cat(checks,0)).iter().any(|mass|!mass.is_finite()){
            return Err("held evidence has zero mass".into());
        }
        Ok(laws.into_iter().map(|(field,relation,aliases)|{
            let aliases=std::array::from_fn(|f|{let [_,_,t,c]=base.byte_dims(f);aliases[f].clone().reshape([documents,slots,t,c])});
            let (relation,aliases)=base.in_rows(relation.reshape([documents,slots,r]),aliases);
            (field,relation,aliases)
        }).collect())
    }
}

/// Each requested (document, slot, field), taken together and one row per pass, equals
/// `one_row`; rows not requested stay zero.
fn equal_one_row_at_a_time(call:&ChainCall,condition:&[ChainEvidence],rows:&[(usize,usize,usize)]) {
    let held=held_rows(call);
    let base=call.without_autodiff().conditioned_bytes(condition);
    let programs=base.inputs(condition,condition).programs;
    assert!(programs.iter().any(Option::is_some)&&programs.iter().any(Option::is_none),"plain and program slots");
    let mut at=call.counts.iter().map(|&count|vec![[false;CHAIN_FIELDS];count]).collect::<Vec<_>>();
    for &(d,s,field) in rows {at[d][s][field]=true;}
    let queries=base.dims().1;
    let r=base.potentials[RELATION].dims()[2];
    for group in [usize::MAX,1] {
        let laws=call.condition_pass(condition).left_out_laws(&at,&held,group).unwrap();
        let fields=laws.iter().map(|law|law.0).collect::<Vec<_>>();
        let mut expected_fields=rows.iter().map(|row|row.2).collect::<Vec<_>>();expected_fields.sort();expected_fields.dedup();
        assert_eq!(fields,expected_fields,"one law per held field");
        for (field,relation,aliases) in laws {
            let one=base.held_field(&held,field);
            let (relation,aliases)=(values(relation.exp()),aliases.map(|law|values(law.exp())));
            for d in 0..call.counts.len() {for s in 0..queries {
                let at_row=|width:usize,values:&[f32]|values[(d*queries+s)*width..(d*queries+s+1)*width].to_vec();
                if !rows.contains(&(d,s,field)) {
                    assert!(at_row(r,&relation).iter().all(|&v|v==0.0),"rows not requested stay zero");
                    continue;
                }
                let (expected_relation,expected_aliases)=one_row(&base,&one,condition,field,d,s);
                for (actual,expected) in at_row(r,&relation).iter().zip(values(expected_relation)) {
                    assert!((actual-expected).abs()<1e-5,"relation law at ({d},{s}) field {field}, group {group}: {actual} vs {expected}");
                }
                for (f,expected) in expected_aliases.into_iter().enumerate() {
                    let width=expected.dims()[2]*expected.dims()[3];
                    for (actual,expected) in at_row(width,&aliases[f]).iter().zip(values(expected)) {
                        assert!((actual-expected).abs()<1e-5,"alias law {f} at ({d},{s}) field {field}, group {group}: {actual} vs {expected}");
                    }
                }
            }}
        }
    }
}

#[test]
fn held_rows_swept_together_equal_one_row_at_a_time_cpu(){
    // Three bytes per token with byte virtual evidence: endpoint alias sets of several byte offsets
    // in plain slots (1 and 2) and in a program slot (0, by document 1's excluded tuple there).
    // Relation rows (an endpoint field's held law at more than one byte needs source metadata).
    let call=with_bytes(documents(&[3,2,3],3,4,3,&device()),3);
    let mut condition=vec![ChainEvidence::hidden(3),ChainEvidence::hidden(2),ChainEvidence::hidden(3)];
    condition[0].fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    condition[0].fields[0][1]=FieldEvidence::EndpointValues(vec![point(0,0),point(0,2),point(1,1)]);
    condition[0].fields[0][2]=FieldEvidence::EndpointValues(vec![point(2,0)]);
    condition[0].fields[2][RELATION]=FieldEvidence::Values(vec![2]);
    condition[1].fields[0][RELATION]=FieldEvidence::Values(vec![2]);
    condition[1].fields[1][RELATION]=FieldEvidence::Values(vec![1]);
    condition[1].fields[1][3]=FieldEvidence::EndpointValues(vec![point(1,0),point(1,2)]);
    condition[1].slot_absent=vec![vec![TupleSet{relations:vec![2],subjects:vec![[point(0,0),point(1,0)]],objects:vec![[point(2,0),point(0,0)]]}],Vec::new()];
    condition[2].fields[1][RELATION]=FieldEvidence::Values(vec![1]);
    condition[2].fields[1][4]=FieldEvidence::EndpointValues(vec![point(0,1)]);
    condition[2].fields[2][2]=FieldEvidence::Values(vec![1]);
    equal_one_row_at_a_time(&call,&condition,&[(0,0,RELATION),(0,2,RELATION),(1,0,RELATION),(1,1,RELATION),(2,1,RELATION),(2,2,RELATION)]);
    // One byte per token: relation and endpoint rows, two fields held at one slot, alias sets of
    // several tokens, and excluded tuples (document 1's make slot 0 a program slot of every row).
    let call=documents(&[3,1,2],3,4,3,&device());
    let mut condition=vec![ChainEvidence::hidden(3),ChainEvidence::hidden(1),ChainEvidence::hidden(2)];
    condition[0].fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    condition[0].fields[0][1]=FieldEvidence::EndpointValues(vec![point(0,0),point(1,0)]);
    condition[0].fields[0][3]=FieldEvidence::EndpointValues(vec![point(2,0)]);
    condition[0].fields[2][2]=FieldEvidence::Values(vec![0]);
    condition[1].fields[0][2]=FieldEvidence::EndpointValues(vec![point(1,0)]);
    condition[1].absent=vec![TupleSet{relations:vec![1],subjects:vec![[point(0,0),point(1,0)]],objects:vec![[point(2,0),point(0,0)]]}];
    condition[2].fields[1][1]=FieldEvidence::Values(vec![1]);
    condition[2].fields[1][RELATION]=FieldEvidence::Values(vec![2]);
    equal_one_row_at_a_time(&call,&condition,&[(0,1,RELATION),(0,0,1),(0,0,3),(2,1,1),(1,0,2),(1,0,RELATION),(0,2,2)]);
}

/// Every real row of the documents held at `field`, taken in one group and in groups (padded to a
/// power of two by repeating the last row): every law finite, and sampled rows equal to the
/// one-row law.
fn many_rows(counts:&[usize],queries:usize,states:usize,width:usize,field:usize,device:&Device) {
    let call=documents(counts,queries,states,width,device);
    let mut condition=counts.iter().map(|&count|ChainEvidence::hidden(count)).collect::<Vec<_>>();
    for evidence in &mut condition {if !evidence.fields.is_empty() {evidence.fields[0][RELATION]=FieldEvidence::Values(vec![1]);}}
    let held=held_rows(&call);
    let at=counts.iter().enumerate().map(|(d,&count)|(0..count).map(|s|{let mut flags=[false;CHAIN_FIELDS];
        flags[field]=!(s==0&&d%2==0&&field==RELATION&&count>1);flags}).collect::<Vec<_>>()).collect::<Vec<_>>();
    let rows=at.iter().flatten().filter(|flags|flags[field]).count();
    // All rows in one pass, and groups of 256 and of 4 rows (the pass's byte-law element budget).
    let per_row=4*width;
    let relation=[usize::MAX,per_row*256,per_row*4].map(|elements|{
        let laws=call.condition_pass(&condition).left_out_laws(&at,&held,elements).unwrap_or_else(|error|panic!("{rows} rows: {error}"));
        let (_,relation,_)=laws.into_iter().next().expect("the held field's laws");
        let relation=values(relation.exp());
        assert!(relation.iter().all(|v|v.is_finite()),"{rows} rows, {elements} elements per pass: nonfinite held law");
        relation
    });
    assert!(relation.iter().all(|values|values.iter().zip(&relation[0]).all(|(a,b)|(a-b).abs()<1e-5)),"{rows} rows: groupings differ");
    let relation=relation[0].clone();
    let base=call.without_autodiff().conditioned_bytes(&condition);
    let one=base.held_field(&held,field);
    let r=base.potentials[RELATION].dims()[2];
    let requested=at.iter().enumerate().flat_map(|(d,row)|row.iter().enumerate().filter(|(_,flags)|flags[field]).map(move |(s,_)|(d,s))).collect::<Vec<_>>();
    for &(d,s) in [requested.first(),requested.get(requested.len()/2),requested.last()].into_iter().flatten() {
        let (expected,_)=one_row(&base,&one,&condition,field,d,s);
        let actual=&relation[(d*queries+s)*r..(d*queries+s+1)*r];
        for (a,e) in actual.iter().zip(values(expected)) {assert!((a-e).abs()<1e-5,"{rows} rows, row ({d},{s}): {a} vs {e}");}
    }
}

/// One to 512 rows from 1, 2 and 8 documents with different slot counts, each taken in one group
/// and in groups of 256 and of 4 rows. `DRE_PROBE=documents,slots,states,width` adds one case of
/// that size (equal slot counts, relation field).
fn many_row_cases(device:&Device) {
    for (counts,queries) in [(vec![1],1),(vec![2,1],2),(vec![8,3,5,1,8,2,7,4],8),(vec![8;16],8),(vec![8;32],8),(vec![8;64],8),
        (vec![38;8],38),(vec![38,20,38,5,38,38,12,38],38)] {
        for field in [RELATION,1] {many_rows(&counts,queries,4,3,field,device);}
    }
    if let Ok(probe)=std::env::var("DRE_PROBE") {
        let [documents,queries,states,width]=<[usize;4]>::try_from(probe.split(',').map(|x|x.parse().unwrap()).collect::<Vec<_>>()).unwrap();
        eprintln!("probe {documents} documents x {queries} slots, {states} states, width {width}");
        many_rows(&vec![queries;documents],queries,states,width,RELATION,device);
    }
}

#[test]
fn held_rows_of_many_copies_and_mixed_slot_counts_cpu(){many_row_cases(&device());}

#[test]
fn held_rows_of_many_copies_and_mixed_slot_counts_gpu(){many_row_cases(&dre_core::gpu_device());}

fn near(actual:&[f32],expected:&[f32],what:&str) {
    assert_eq!(actual.len(),expected.len(),"{what}");
    for (index,(a,e)) in actual.iter().zip(expected).enumerate() {
        assert!(a==e||(a-e).abs()<=1e-5*e.abs().max(1.0),"{what}[{index}]: {a} vs {e}");
    }
}

#[test]
fn wave5a_tree_typed_edges_drive_queries_and_backward_draws_cpu() {
    let device=device();
    let mut call=Toy::random(17,2,2,2,2,2,false).call(&device);
    // The W preferences flip on edges 0 and 3. E flips on edges 1 and 4.
    // The roots alternate, and both endpoint branches start from each slot's root.
    let edge_weights=[[-40.0,0.0,0.0,-40.0],[0.0;4],[0.0,-40.0,-40.0,0.0],
        [-40.0,0.0,0.0,-40.0],[0.0;4]];
    let edge_gates=[[0.0;4],[-40.0,0.0,0.0,-40.0],[0.0;4],[0.0;4],
        [-40.0,0.0,0.0,-40.0]];
    call.role_log_transitions=Some(float(edge_weights.into_iter().flatten().collect(),[5,2,2],&device));
    call.gates=float(edge_gates.into_iter().flatten().cycle().take(40).collect(),[1,2,5,2,2],&device);
    call.log_initial=float(vec![0.0,-80.0],[2],&device);
    call.initial_gates=Tensor::zeros([1,2],&device);
    for table in &mut call.tables[1..] {
        *table=float(vec![0.0,-40.0,-40.0,0.0],[1,2,2],&device);
    }

    let mut condition=ChainEvidence::hidden(2);
    for fields in &mut condition.fields {fields[RELATION]=FieldEvidence::Values(vec![1]);}
    condition.set_slot_endpoint_pairs(1,0,vec![[point(0,0),point(0,0)]]);
    let pass=call.condition_pass(&[condition.clone()]);
    for seed in 0..4 {
        let draw=call.sample(&pass,&ChainUniforms::from_seed(seed,call.documents()));
        assert_eq!(draw.documents[0].facts,vec![[1,1,1,1,0],[1,0,0,0,1]]);
    }

    let queries=(0..2).map(|slot| {
        let mut evidence=condition.fields[slot].clone();
        evidence[3]=FieldEvidence::Values(vec![1]);
        SlotQuery{slot,evidence,condition:condition.fields[slot].clone()}
    }).collect::<Vec<_>>();
    let answers=call.slot_queries(&[condition.clone()],0,&queries,&queries);
    let expected=queries.iter().map(|query| {
        let mut evidence=condition.clone();
        evidence.fields[query.slot]=query.evidence.clone();
        values(call.log_evidence_under(&[evidence],&[condition.clone()]))[0]
    }).collect::<Vec<_>>();
    near(&answers.log_evidence.iter().map(|&v|v as f32).collect::<Vec<_>>(),&expected,"typed-edge slot partitions");
    for relation in answers.relation {
        near(&relation.into_iter().map(|p|p as f32).collect::<Vec<_>>(),&[0.0,1.0],"typed-edge relation law");
    }
}

#[test]
fn wave5a_tree_draws_independent_roles_given_the_root_cpu() {
    let mut toy=Toy::random(113,1,2,2,2,2,false);
    for fields in &mut toy.potential {fields[0].fill(0.0);}
    for table in &mut toy.table {for row in table {row.fill(0.0);}}
    let call=toy.call(&Device::cpu());
    let pass=call.condition_pass(&[ChainEvidence::hidden(1)]);
    let mut frequencies=[[0;2];2];
    let mut empty=0;
    for branch in [0.25,0.75] {
        for subject in [0.25,0.75] {
            for object in [0.25,0.75] {
                let mut stream=vec![0.25;ChainUniforms::per_document(1)];
                stream[1]=branch;
                stream[1+11]=subject;
                stream[1+4]=object;
                let draw=call.sample(&pass,&ChainUniforms{documents:vec![stream]});
                let fact=draw.documents[0].facts[0];
                if fact[RELATION]==call.no_relation {empty+=1;}
                else {frequencies[fact[1]][fact[3]]+=1;}
            }
        }
    }
    assert_eq!(empty,4);
    assert_eq!(frequencies,[[1;2];2]);
}

#[test]
fn h152_circuit_queries_preserve_compact_role_pairs_cpu() {
    let mut call=documents(&[3,2],3,4,4,&device());
    call.endpoint_layout=Some(crate::chain_circuit::endpoints::EndpointLayout::new(9,vec![(1,3),(5,3)]));
    let mut condition=vec![ChainEvidence::hidden(3),ChainEvidence::hidden(2)];
    let allowed=vec![[point(5,0),point(5,0)],[point(6,0),point(7,0)]];
    condition[0].fields[1][RELATION]=FieldEvidence::Values(vec![1]);
    condition[1].set_slot_endpoint_pairs(1,0,allowed.clone());
    condition[1].fields[1][RELATION]=FieldEvidence::Values(vec![1]);
    let mut impossible=condition.clone();
    impossible[0].set_slot_endpoint_pairs(2,0,allowed.clone());
    let compact=call.compact_evidence(&impossible);
    assert!(compact[0].endpoint_pairs(2,0).is_some_and(|pairs|pairs.is_empty()));
    assert!(compact[0].endpoint_pairs(2,1).is_none());
    let mut evidence=condition.clone();
    evidence[1].fields[1][1]=FieldEvidence::EndpointValues(vec![point(5,0)]);
    let query=SlotQuery{slot:1,evidence:evidence[1].fields[1].clone(),condition:condition[1].fields[1].clone()};
    let answers=call.slot_queries(&condition,1,&[query],&[]);
    let expected=values(call.log_evidence_under(&evidence,&condition))[1];
    near(&[answers.log_evidence[0] as f32],&[expected],"physical alias pair picked into an interior slot");

    let pass=call.condition_pass(&condition);
    for seed in 0..8 {
        let draw=call.sample(&pass,&ChainUniforms::from_seed(seed,call.documents()));
        assert_eq!(draw.documents[0].facts[1][RELATION],1);
        let endpoints=draw.documents[1].endpoints[1];
        assert!(allowed.contains(&[endpoints[0],endpoints[1]]));
    }
}

#[test]
fn wave5a_tree_left_out_keeps_the_held_end_pair_cpu() {
    let call=documents(&[2,2],2,4,3,&device());
    let mut condition=ChainEvidence::hidden(2);
    condition.fields[1][RELATION]=FieldEvidence::Values(vec![1]);
    condition.fields[1][1]=FieldEvidence::EndpointValues(vec![point(0,0)]);
    condition.fields[1][2]=FieldEvidence::EndpointValues(vec![point(1,0)]);
    condition.set_slot_endpoint_pairs(1,0,vec![[point(0,0),point(1,0)],[point(1,0),point(2,0)]]);
    let mut held=held_rows(&call);
    held.held[0][1][1]=true;
    let pass=call.condition_pass(&[condition,ChainEvidence::hidden(2)]);
    let law=pass.left_out_laws(&held.held,&held,usize::MAX).unwrap();
    let (_,_,aliases)=&law[0];
    let start=values(aliases[0].clone().slice([0..1,1..2]).exp());
    near(&start,&[1.0,0.0,0.0],"holding the end leaves only its paired start");
    let scores=call.held_log_probabilities(&pass,&held).unwrap();
    near(&[scores[0][1][1].unwrap() as f32],&[0.0],"held start probability");
}

#[test]
fn h154_reduced_margin_sizes_chunks_by_byte_laws_cpu() {
    let per_row=|tokens:usize|(tokens+1)*64*std::mem::size_of::<f32>();
    assert!(held_margin_rows(0).unwrap() > 10, "relation uses no alias workspace");
    for (tokens,rows,expected) in [(4096,10,31_464_960),(8192,5,31_461_120)] {
        let bytes=per_row(tokens);
        assert_eq!(held_margin_rows(bytes).unwrap(),rows);
        assert_eq!(rows*bytes*HELD_MARGIN_ALIAS_SETS,expected);
        assert!(expected<=HELD_MARGIN_ALIAS_BYTES);
        assert!((rows+1)*bytes*HELD_MARGIN_ALIAS_SETS>HELD_MARGIN_ALIAS_BYTES);
    }
}

#[test]
fn preopen_multi_trajectory_held_rows_match_dense_cpu() {
    use crate::{plan::SlotPlan, pointer::{SourcePointerContext, SourcePointerDocument}};
    use dre_core::DocumentLayout;

    let device = device();
    device.seed(154);
    let counts = [3, 2, 1, 3];
    let layout = DocumentLayout::one_document_per_row(&[2; 4], 2);
    let plan = SlotPlan::queries(&layout, &counts.map(|count| vec![count])).unwrap();
    let source = (0..counts.len()).map(|row| {
        let (text, token_offsets) = match row {
            1 => ("aé", &[(0, 1), (1, 3)]),
            2 => ("éa", &[(0, 3), (2, 3)]),
            _ => ("éa", &[(0, 2), (2, 3)]),
        };
        SourcePointerDocument { row, document: 0, first_token: 0, text, token_offsets }
    }).collect::<Vec<_>>();
    let context = SourcePointerContext::new(&plan, pattern([1, 4, 2, 2], 0.9, 0.1, &device).reshape([4, 2, 2]),
        &source, Tensor::zeros([2], &device)).unwrap();
    let reference = FieldReference::new(&plan, &context).unwrap();
    assert_eq!(reference.endpoint_support_size(0), reference.endpoint_support_size(6));
    assert!(reference.legal_pairs(0).len() < reference.legal_pairs(6).len());
    let bytes = context.byte_classes;
    let heads = HeadOutputs {
        relations: float(vec![0.1, 0.2, 0.2, 0.1, 0.0, 0.1], [3, 2], &device), no_relation: 2,
        relation_log_potential: pattern([1, 4, 3, 3], 0.8, 0.1, &device).reshape([4, 3, 3]),
        endpoint_log_potential: std::array::from_fn(|f| pattern([1, 4, 3, 3], 0.2, f as f32, &device).reshape([4, 3, 3])),
        byte_conditionals: ByteConditionals {
            queries: pattern([4, 4, 3, bytes], 0.5, 0.2, &device).reshape([4, 12, bytes]),
            source: pattern([1, 4, 3, bytes], 0.5, 0.2, &device).reshape([4, 3, bytes]),
        },
        transition_log_gates: pattern([4, 3, 2, 2], 0.5, 0.2, &device),
        initial_log_gates: Tensor::zeros([4, 3, 2], &device), virtual_evidence: None,
    };
    let circuit = ChainCircuitConfig::new(2).with_states(4).with_gate_groups(2).init(&device);
    let call = circuit.call(&context, &heads, 1.0);
    let mut condition = counts.map(ChainEvidence::hidden);
    let mut selected = counts.map(|slots| vec![[None; CHAIN_FIELDS]; slots]);
    for (d, condition) in condition.iter_mut().enumerate() {
        for (s, fields) in condition.fields.iter_mut().enumerate() {
            let owner = d * 3 + s;
            let empty = (d, s) == (3, 2);
            let relation = if empty { 2 } else { (d + s) % 2 };
            fields[RELATION] = FieldEvidence::Values(vec![relation]);
            selected[d][s][RELATION] = Some(relation);
            for f in 1..CHAIN_FIELDS {
                let index = if empty { reference.inactive_index(owner) }
                    else if f == 4 { reference.none_index(owner) }
                    else { reference.boundary_index(owner, reference.boundaries(owner)[1]).unwrap() };
                fields[f] = if empty { FieldEvidence::Values(vec![context.none + 1]) }
                    else { FieldEvidence::EndpointValues(reference.aliases(owner, index).to_vec()) };
                selected[d][s][f] = Some(index);
            }
        }
    }
    let at = selected.iter().map(|doc| doc.iter().map(|fields| fields.map(|value| value.is_some())).collect()).collect::<Vec<_>>();
    let held = HeldRows {
        relation: heads.relation_log_potential.clone() * 0.7,
        endpoints: heads.endpoint_log_potential.clone().map(|v| v * 0.8),
        byte_queries: std::array::from_fn(|f| heads.byte_conditionals.queries.clone()
            .narrow(0, f, 1).reshape([4, 3, bytes]) * 1.7),
        held: at.clone(), byte_sums: None,
    };
    let pass = call.condition_pass(&condition);
    let dense = pass.left_out_canonical_marginals(&at, &held, &reference).unwrap();
    let (margins, retained) = pass.held_value_and_runner_up_log_masses(&selected, &held, &reference, true).unwrap();
    let sparse = pass.left_out_canonical_rows(&at, &held, &reference).unwrap();
    let mut chunks = 0;
    pass.visit_left_out_chunks(&at, &held, &reference, |_, rows, _, _, _| {
        assert_eq!(rows.len(), 9);
        chunks += 1;
        Ok(())
    }).unwrap();
    assert_eq!(chunks, CHAIN_FIELDS, "one mixed-document chunk per field");

    let exact = |actual: &[f32], expected: &[f32], label: &str| {
        assert_eq!(actual.len(), expected.len(), "{label}");
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(a == e || (a - e).abs() <= 1e-5, "{label}[{index}]: {a} vs {e}");
        }
    };
    for ((field, dense), (kept, recomputed)) in dense.into_iter().zip(retained.iter().zip(&sparse)) {
        assert_eq!(field, kept.field);
        assert_eq!(kept.owners, recomputed.owners);
        let canonical = if field == RELATION { &dense.log_relation } else { &dense.log_endpoints[field - 1] };
        let width = canonical.dims()[2];
        let reference_values = values(canonical.clone());
        let kept_values = values(kept.log_mass.clone());
        exact(&kept_values, &values(recomputed.log_mass.clone()), "retained and sparse canonical");
        for (i, &owner) in kept.owners.iter().enumerate() {
            let expected = &reference_values[owner * width..(owner + 1) * width];
            exact(&kept_values[i * width..(i + 1) * width], expected, "dense canonical");
            let (d, s) = (owner / 3, owner % 3);
            let chosen = selected[d][s][field].unwrap();
            let runner_up = expected.iter().enumerate().filter(|(index, _)| *index != chosen)
                .map(|(_, &mass)| mass).fold(f32::NEG_INFINITY, f32::max);
            let (actual_held, actual_runner_up) = margins[d][s][field].unwrap();
            exact(&[actual_held, actual_runner_up], &[expected[chosen], runner_up], "dense margin");
        }
        if field == RELATION {
            assert!(kept.log_aliases.is_none());
            continue;
        }
        let aliases = kept.log_aliases.as_ref().unwrap();
        let alias_width = aliases.dims()[1];
        let actual = values(aliases.clone());
        let dense_aliases = values(dense.log_aliases[field - 1].clone());
        let physical_width = context.none + 1;
        for (i, &owner) in kept.owners.iter().enumerate() {
            let expected = reference.legal_pairs(owner).iter()
                .map(|point| dense_aliases[(owner * physical_width + point.token) * bytes + point.byte_offset])
                .collect::<Vec<_>>();
            exact(&actual[i * alias_width..i * alias_width + expected.len()], &expected, "dense legal aliases");
            assert!(actual[i * alias_width + expected.len()..(i + 1) * alias_width].iter().all(|&mass| mass == f32::NEG_INFINITY));
        }
    }
}

fn packed_alias_case(device:&Device)->(crate::pointer::SourcePointerContext,FieldReference,HeadOutputs) {
    use crate::plan::SlotPlan;
    use crate::pointer::{SourcePointerContext,SourcePointerDocument};
    use dre_core::DocumentLayout;

    let layout=DocumentLayout::packed(vec![vec![2,1]],4);
    let plan=SlotPlan::queries(&layout,&[vec![3,2]]).unwrap();
    let context=SourcePointerContext::new(&plan,float(vec![0.2;8],[1,4,2],device),&[
        SourcePointerDocument{row:0,document:0,first_token:0,text:"éa",token_offsets:&[(0,2),(2,3)]},
        SourcePointerDocument{row:0,document:1,first_token:2,text:"éb",token_offsets:&[(0,3)]},
    ],Tensor::zeros([2],device)).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();
    let slots=5;
    let tokens=context.none+1;
    let bytes=context.byte_classes;
    let heads=HeadOutputs{
        relations:float(vec![0.1,0.2,0.2,0.1,0.0,0.1],[3,2],device),no_relation:2,
        relation_log_potential:float(vec![0.1;slots*3],[1,slots,3],device),
        endpoint_log_potential:std::array::from_fn(|_|Tensor::zeros([1,slots,tokens],device)),
        byte_conditionals:ByteConditionals{
            queries:pattern([1,4,slots,bytes],0.5,0.2,device).reshape([4,slots,bytes]),
            source:float((0..tokens*bytes).map(|i|(i as f32*0.2).sin()).collect(),[1,tokens,bytes],device),
        },
        transition_log_gates:Tensor::zeros([1,slots,2,2],device),
        initial_log_gates:Tensor::zeros([1,slots,2],device),virtual_evidence:None,
    };
    (context,reference,heads)
}

#[test]
fn wave5a_token_marginals_match_explicit_byte_laws_cpu() {
    let device=Device::cpu();
    let (context,_,heads)=packed_alias_case(&device);
    let circuit=ChainCircuitConfig::new(2).with_states(4).with_gate_groups(2).init(&device);
    let call=circuit.call(&context,&heads,0.1);
    let mut condition=vec![ChainEvidence::hidden(3),ChainEvidence::hidden(2)];
    condition[0].ordered_endpoints=true;
    condition[0].fields[1][1]=FieldEvidence::EndpointValues(vec![point(0,2),point(1,0)]);
    condition[1].set_slot_endpoint_pairs(0,0,vec![[point(2,0),point(2,2)]]);
    let pass=call.condition_pass(&condition);
    let reduced=pass.token_marginals();
    assert!(pass.swept.get().is_none(),"token marginals do not build byte laws");
    let explicit=call.field_marginals(&pass.evidence_posterior());
    near(&values(reduced.relation),&values(explicit.relation),"packed relation marginals");
    for (a,b) in reduced.endpoints.into_iter().zip(explicit.endpoints) {
        near(&values(a),&values(b),"packed endpoint marginals");
    }
}

#[test]
fn wave4a_batched_held_margins_match_dense_laws_with_aliases_and_none_cpu() {
    let device=Device::cpu();
    device.seed(154);
    let (context,reference,heads)=packed_alias_case(&device);
    let [_,slots,bytes]=heads.byte_conditionals.queries.dims();
    let circuit=ChainCircuitConfig::new(2).with_states(4).with_gate_groups(2).init(&device);
    let call=circuit.call(&context,&heads,1.0);
    let mut condition=vec![ChainEvidence::hidden(3),ChainEvidence::hidden(2)];
    let shared=reference.boundary_index(0,2).unwrap();
    assert_eq!(reference.aliases(0,shared).len(),2);
    condition[0].fields[0][RELATION]=FieldEvidence::Values(vec![0]);
    condition[0].fields[0][1]=FieldEvidence::EndpointValues(reference.aliases(0,shared).to_vec());
    condition[0].fields[1][1]=FieldEvidence::EndpointValues(vec![point(context.none,0)]);
    condition[0].fields[2][1]=FieldEvidence::Values(vec![context.none+1]);
    condition[1].fields[0][1]=FieldEvidence::EndpointValues(vec![point(2,0)]);
    condition[1].set_slot_endpoint_pairs(0,0,vec![[point(2,0),point(2,2)]]);
    let mut selected=vec![vec![[None;CHAIN_FIELDS];3],vec![[None;CHAIN_FIELDS];2]];
    selected[0][0][RELATION]=Some(0);
    selected[0][0][1]=Some(shared);
    selected[0][1][1]=Some(reference.none_index(1));
    selected[0][2][1]=Some(reference.inactive_index(2));
    selected[1][0][1]=Some(reference.boundary_index(3,0).unwrap());
    let at=selected.iter().map(|doc|doc.iter().map(|fields|fields.map(|value|value.is_some()))
        .collect::<Vec<_>>()).collect::<Vec<_>>();
    // The saved byte queries differ from the current ones.
    let held=HeldRows{
        relation:heads.relation_log_potential.clone()*0.5,
        endpoints:heads.endpoint_log_potential.clone(),
        byte_queries:std::array::from_fn(|f|heads.byte_conditionals.queries.clone()
            .narrow(0,f,1).reshape([1,slots,bytes])*1.9),
        held:at.clone(),byte_sums:None,
    };
    let pass=call.condition_pass(&condition);
    let before=dre_core::profile::host_readback_counts().calls;
    let (actual, retained)=pass.held_value_and_runner_up_log_masses(&selected,&held,&reference,true).unwrap();
    assert_eq!(dre_core::profile::host_readback_counts().calls-before,1,"all documents and fields share a readback");
    let dense=pass.left_out_canonical_marginals(&at,&held,&reference).unwrap();
    for (field,law) in dense {
        let compact=retained.iter().find(|row| row.field == field).expect("retained field");
        let compact_logs=values(compact.log_mass.clone());
        let law=if field==RELATION {law.log_relation} else {law.log_endpoints[field-1].clone()};
        let width=law.dims()[2];
        let logs=values(law);
        let held_call=pass.call.held_field(&held,field);
        for (d,document) in call.documents().iter().enumerate() {
            for (s,&owner) in document.slots.iter().enumerate() {
                let Some(index)=selected[d][s][field] else {
                    assert_eq!(actual[d][s][field],None);
                    continue;
                };
                let row=&logs[owner*width..(owner+1)*width];
                let selected_row=compact.owners.iter().position(|&at| at==owner).expect("retained owner");
                near(&compact_logs[selected_row*width..(selected_row+1)*width],row,"retained canonical law");
                let expected=[row[index],row.iter().enumerate().filter(|(i,_)|*i!=index)
                    .map(|(_,value)|*value).fold(f32::NEG_INFINITY,f32::max)];
                let (score,runner_up)=actual[d][s][field].unwrap();
                near(&[score,runner_up],&expected,"canonical margin from full marginal blocks");
                let (relation,aliases)=one_row(&pass.call,&held_call,&pass.condition,field,d,s);
                let relation=values(relation);
                let masses=if field==RELATION {relation.iter().map(|&mass|f64::from(mass)).collect::<Vec<_>>()} else {
                    let aliases=values(aliases[field-1].clone());
                    let doc_aliases=reference.document_aliases(document.row,document.source_document);
                    doc_aliases.iter().enumerate().map(|(i,points)|if i==reference.inactive_index(owner) {
                        f64::from(relation[heads.no_relation])
                    } else {
                        points.iter().map(|&point|{
                            let point=pass.call.endpoint_layout.as_ref().unwrap().point(d,point).unwrap();
                            f64::from(aliases[point.token*bytes+point.byte_offset])
                        }).sum()
                    }).collect()
                };
                let best=masses.iter().enumerate().filter(|(i,_)|*i!=index).map(|(_,mass)|*mass).fold(0.0,f64::max);
                near(&[score,runner_up],&[masses[index].ln() as f32,best.ln() as f32],"whole-chain held-law oracle");
            }
        }
    }
    assert_eq!(actual[1][0][1].unwrap().1,f32::NEG_INFINITY,"singleton role-pair support");
}

#[test]
fn wave5a_tree_ordered_pair_draws_and_slot_queries_use_raw_byte_order_cpu() {
    use crate::pointer::SourceToken;
    use std::sync::Arc;

    let mut call=with_bytes(documents(&[1],1,4,3,&device()),3);
    let tokens=vec![
        Some(SourceToken{document:0,start:0,end:2,valid_offsets:vec![0,1,2]}),
        Some(SourceToken{document:0,start:2,end:4,valid_offsets:vec![0,1,2]}),
        None,
    ];
    call.endpoint_order=Some(EndpointOrder::new(Arc::new(vec![Arc::new(tokens)]),vec![(0,0,1)]));
    let mut condition=ChainEvidence::hidden(1);
    condition.ordered_endpoints=true;
    condition.fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    let pass=call.condition_pass(&[condition.clone()]);
    for seed in 0..8 {
        let draw=call.sample(&pass,&ChainUniforms::from_seed(seed,call.documents()));
        for pair in draw.documents[0].endpoints[0].chunks_exact(2) {
            if pair[0].token<2&&pair[1].token<2 {
                let raw=|point:&PointerEndpoint| 2*point.token+point.byte_offset;
                assert!(raw(&pair[0])<raw(&pair[1]),"reversed or zero-width span: {pair:?}");
            }
        }
    }
    let query=|start,end| {
        let mut evidence=condition.fields[0].clone();
        evidence[1]=FieldEvidence::EndpointValues(vec![start]);
        evidence[2]=FieldEvidence::EndpointValues(vec![end]);
        SlotQuery{slot:0,evidence,condition:condition.fields[0].clone()}
    };
    let queries=[query(point(0,0),point(0,2)),query(point(0,2),point(0,0)),
        query(point(0,1),point(0,1)),query(point(0,2),point(1,0)),query(point(2,0),point(2,0))];
    let answers=call.slot_queries(&[condition],0,&queries,&[]);
    assert!(answers.log_evidence[0].is_finite(),"same-token positive width");
    assert_eq!(&answers.log_evidence[1..4],&[f64::NEG_INFINITY;3]);
    assert!(answers.log_evidence[4].is_finite(),"positive NONE");
}

#[test]
fn h158_streaming_ordered_pair_ffbs_keeps_the_keyed_draw_across_chunks_cpu() {
    use crate::chain_partial::ORDERED_TEST_CHUNK_ROWS;
    use crate::pointer::SourceToken;
    use std::sync::Arc;

    let mut call=with_bytes(documents(&[2],2,4,3,&Device::cpu()),3);
    let source=vec![
        Some(SourceToken{document:0,start:0,end:2,valid_offsets:vec![0,1,2]}),
        Some(SourceToken{document:0,start:2,end:4,valid_offsets:vec![0,1,2]}),
        None,
    ];
    call.endpoint_order=Some(EndpointOrder::new(Arc::new(vec![Arc::new(source)]),vec![(0,0,1)]));
    let mut evidence=ChainEvidence::hidden(2);
    evidence.ordered_endpoints=true;
    evidence.fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    let draw=|chunk|{
        ORDERED_TEST_CHUNK_ROWS.with(|rows|{
            let previous=rows.replace(chunk);
            let pass=call.condition_pass(std::slice::from_ref(&evidence));
            let samples=[8,51,190].map(|seed|{
                let uniforms=ChainUniforms::from_seed(seed,call.documents());
                let sample=call.sample(&pass,&uniforms);
                let doc=&sample.documents[0];
                (doc.count,doc.facts.clone(),doc.endpoints.clone())
            });
            rows.set(previous);
            samples
        })
    };
    let reference=draw(None);
    assert_eq!(draw(Some(1)),reference);
    for (_,facts,endpoints) in reference {
        assert_eq!(facts[0][RELATION],1);
        for pair in endpoints[0].chunks_exact(2) {
            if pair[0].token<2&&pair[1].token<2 {
                let raw=|point:&PointerEndpoint|2*point.token+point.byte_offset;
                assert!(raw(&pair[0])<raw(&pair[1]));
            }
        }
    }
}

#[test]
fn h158_streaming_ordered_pair_byte_draws_match_the_copied_bank_cpu() {
    use crate::chain_circuit::{ByteLaw, FactoredByteLaw};
    let device=Device::cpu();
    let factored=FactoredByteLaw {
        query:float(vec![0.1,-0.3],[1,1,2],&device),
        source:float(vec![-0.1,-1.7,-2.3,-0.5,-1.9,-4.0,-0.7,-2.6],[1,4,2],&device),
        outside:crate::plan::boolean(vec![false;8],[1,4,2],&device),
        tilt:None,
    };
    let dense=ByteLaw::Factored(factored.clone()).rows(&[(0,0)]).reshape([1,1,4,2]);
    let temperature=0.4;
    let reference = ByteLaw::Dense(dense);
    let streamed = ByteLaw::Factored(factored);
    let points = [point(0, 0), point(1, 0), point(1, 1), point(3, 0)];
    let entries = points.map(|point| (0, 0, point));
    let event = [-0.2, -0.4, -0.7, -1.0];
    for except in [false, true] {
        let draw = |law: &ByteLaw, uniform| {
            let values = if except {
                host(law.rows(&[(0, 0)]) / temperature)
            } else {
                host(law.gather(&entries) / temperature)
            };
            let tokens = [0, 1, 3];
            let score = |index, mass| {
                let token = if except { index } else { tokens[index] };
                event[token] + mass - token as f64
            };
            sample_restricted(&points, except, &values, 4, 2, score, [uniform, 1.0 - uniform])
        };
        for u in [0.0, 0.2, 0.5, 0.999] {
            assert_eq!(draw(&streamed, u), draw(&reference, u));
        }
    }
}

#[test]
fn selected_field_draws_match_full_bank_reads_cpu() {
    let device = Device::cpu();
    let mut call = with_bytes(documents(&[2, 2], 2, 4, 3, &device), 3);
    call.temperature = 0.4;
    let field = RELATION + 1;
    let condition = [ChainEvidence::hidden(2), ChainEvidence::hidden(2)];
    let full_table = call.tables[field].clone();
    let points = vec![point(0, 0), point(0, 1), point(2, 1)];
    for table in [full_table.clone(), full_table.narrow(0, 0, 1)] {
        call.tables[field] = table;
        let pass = call.condition_pass(&condition);
        let call = &pass.call;
        let bank = &pass.banks.as_ref().unwrap()[field];
        let [documents, slots, classes] = bank.potential.dims();
        let [table_documents, _, states] = bank.table.dims();
        let event = host(call.leaf_event(bank, &pass.condition, field, &call.padded()).0);
        let table = host(bank.table.clone());
        let sums = bank.byte_sum.as_ref().map(|sum| host(sum.clone()));
        let mut requests: [Vec<FieldDraw>; CHAIN_FIELDS] = std::array::from_fn(|_| Vec::new());
        for (document, slot, state, except) in [(0, 0, 1, true), (0, 1, 3, false), (1, 0, 2, false), (1, 1, 1, true)] {
            requests[field].push(FieldDraw {
                source_document: document,
                target: (1 - document, slot),
                state,
                uniforms: [0.75, 0.35],
                values: FieldDrawValues::Aliases { points: points.clone(), except },
            });
        }
        let inactive = point(classes, 0);
        let mut actual = vec![DocumentSample {
            count: 0,
            facts: vec![[classes; CHAIN_FIELDS]; slots],
            endpoints: vec![[inactive; 4]; slots],
        }; documents];
        assert!(call.draw_selected_fields(&pass, &requests, &mut actual).iter().all(Vec::is_empty));
        let law = bank.byte_law.as_ref().unwrap();
        for draw in &requests[field] {
            let (document, (target, slot)) = (draw.source_document, draw.target);
            let table_document = if table_documents == 1 { 0 } else { document };
            let FieldDrawValues::Aliases { except, .. } = &draw.values else { unreachable!() };
            let byte_values = if *except {
                host(law.rows(&[(document, slot)]) / f64::from(call.temperature))
            } else {
                let entries = points.iter().map(|&point| (document, slot, point)).collect::<Vec<_>>();
                host(law.gather(&entries) / f64::from(call.temperature))
            };
            let score = |index, mass| {
                let token = if *except { index } else { [0, 2][index] };
                let at = (document * slots + slot) * classes + token;
                let table_at = (table_document * classes + token) * states + draw.state;
                event[at] - sums.as_ref().map_or(0.0, |sum| sum[at]) + mass + table[table_at]
            };
            let expected = sample_restricted(&points, *except, &byte_values, classes, law.dims()[3], score, draw.uniforms);
            assert_eq!(actual[target].endpoints[slot][field - 1], expected);
            assert_eq!(actual[target].facts[slot][field], expected.token);
        }
    }
}

#[test]
fn h158_streaming_ordered_pair_ffbs_matches_explicit_pair_choices_cpu() {
    use crate::pointer::SourceToken;
    use std::{collections::BTreeSet, sync::Arc};

    let device=Device::cpu();
    let mut call=with_bytes(Toy::random(71,1,1,1,3,3,true).call(&device),3);
    let source=vec![
        Some(SourceToken{document:0,start:0,end:2,valid_offsets:vec![0,1,2]}),
        Some(SourceToken{document:0,start:2,end:4,valid_offsets:vec![0,1,2]}),
        None,
    ];
    call.endpoint_order=Some(EndpointOrder::new(Arc::new(vec![Arc::new(source)]),vec![(0,0,1)]));
    let (start,none)=(point(0,0),point(2,0));
    let ends=[point(0,1),point(1,1)];
    let mut ordered=ChainEvidence::hidden(1);
    ordered.ordered_endpoints=true;
    ordered.fields[0]=[
        FieldEvidence::Values(vec![1]),
        FieldEvidence::EndpointValues(vec![start]),
        FieldEvidence::EndpointValues(ends.to_vec()),
        FieldEvidence::EndpointValues(vec![none]),
        FieldEvidence::EndpointValues(vec![none]),
    ];
    let mut literal=ordered.clone();
    literal.ordered_endpoints=false;
    literal.set_slot_endpoint_pairs(0,0,ends.map(|end|[start,end]).to_vec());
    literal.set_slot_endpoint_pairs(0,1,vec![[none,none]]);
    let ordered=call.condition_pass(&[ordered]);
    let literal=call.condition_pass(&[literal]);
    let mut seen=BTreeSet::new();
    for u in [0.0,0.25,0.75,0.999_999_99] {
        // With one state and one varying endpoint, both factorizations use the
        // same inverse CDF. Repeating u keeps that choice's input fixed.
        let uniforms=ChainUniforms{documents:vec![vec![u;ChainUniforms::per_document(1)]]};
        let expected=call.sample(&literal,&uniforms);
        let actual=call.sample(&ordered,&uniforms);
        assert_eq!(actual.documents[0].facts,expected.documents[0].facts);
        assert_eq!(actual.documents[0].endpoints,expected.documents[0].endpoints);
        seen.insert(actual.documents[0].endpoints[0][1]);
    }
    assert_eq!(seen,BTreeSet::from(ends));
}

/// One alias-set entry alone, from slices of its document and slot: token event `[1,1,V]` and
/// conditional byte law `[1,V,C]`.
fn one_entry(bank:&FieldBank,d:usize,s:usize,points:&[PointerEndpoint],except:bool)->(Tensor<3>,Tensor<3>) {
    let [_,_,classes]=bank.potential.dims();
    let bytes=bank.byte_law.as_ref().unwrap().dense();
    let c=bytes.dims()[3];
    let mut selected=vec![except;classes*c];
    for point in points {selected[point.token*c+point.byte_offset]=!except;}
    let log_bytes=(bytes.slice([d..d+1,s..s+1]).reshape([1,classes,c])/f64::from(bank.byte_temperature))
        .mask_fill(boolean(selected,[1,classes,c],&bank.potential.device()).bool_not(),f32::NEG_INFINITY);
    let top=log_bytes.clone().max_dim(2);
    let top=top.clone().mask_fill(top.lower_elem(-1e30),0.0);
    let weights=(log_bytes-top.clone()).exp();
    let total=weights.clone().sum_dim(2);
    let mut event=bank.potential.clone().slice([d..d+1,s..s+1]);
    if let Some(sum)=&bank.byte_sum {event=event-sum.clone().slice([d..d+1,s..s+1]);}
    if let Some(soft)=&bank.soft {event=event+soft.clone().slice([d..d+1,s..s+1]);}
    (event+(total.clone().log()+top).reshape([1,1,classes]),weights/total.clamp_min(1e-30))
}

/// Alias-set leaves and their derivatives, every entry at once (several documents, slots, and
/// excluded sets), equal each entry alone.
#[test]
fn alias_set_leaves_and_derivatives_equal_each_entry_alone_cpu(){
    use crate::chain_kernels::{endpoint_derivatives,endpoint_leaves};
    use crate::chain_log_product::{log_product,log_product_derivative};
    let call=with_bytes(documents(&[3,2,3],3,4,3,&device()),3);
    let banks=call.banks(&[ChainEvidence::hidden(3),ChainEvidence::hidden(2),ChainEvidence::hidden(3)]);
    let sets=[vec![point(0,0),point(0,2),point(1,1)],vec![point(2,0)],vec![point(1,0),point(1,2),point(2,1)]];
    let entries=[(0,0,0,false),(2,1,1,false),(0,2,2,true),(1,1,0,false),(0,0,1,true),(2,2,2,false),(2,0,0,false)]
        .map(|(d,s,set,except)|(d,s,sets[set].as_slice(),except));
    let [documents,_,classes]=banks[1].potential.dims();
    let states=banks[1].table.dims()[2];
    let derivative=float((0..entries.len()*states).map(|i|((i as f32)*0.37).cos().abs()).collect(),[entries.len(),states],&device());
    for bank in &banks[1..] {
        let leaves=values(endpoint_leaves(bank,&entries));
        let (token,masses,table)=endpoint_derivatives(bank,&entries,derivative.clone());
        let (token,masses)=(values(token),values(masses));
        let mut expected_table=Tensor::<3>::zeros([documents,classes,states],&device());
        let c=bank.byte_law.as_ref().unwrap().dims()[3];
        for (e,&(d,s,points,except)) in entries.iter().enumerate() {
            let (event,conditional)=one_entry(bank,d,s,points,except);
            let table_d=bank.table.clone().slice([d..d+1]);
            let leaf=log_product(event.clone(),table_d.clone())-bank.normaliser.clone().slice([d..d+1,s..s+1]);
            near(&leaves[e*states..(e+1)*states],&values(leaf),"leaf");
            let incoming=derivative.clone().slice([e..e+1]).reshape([1,1,states]);
            let (entry_token,entry_table)=log_product_derivative(event,table_d,incoming);
            near(&token[e*classes..(e+1)*classes],&values(entry_token.clone()),"token derivative");
            near(&masses[e*classes*c..(e+1)*classes*c],&values(entry_token.reshape([1,classes,1])*conditional),"alias masses");
            expected_table=expected_table.clone().slice_assign([d..d+1],expected_table.slice([d..d+1])+entry_table);
        }
        near(&values(table),&values(expected_table),"table derivative");
    }
}

#[test]
fn singleton_alias_leaves_match_dense_product_bitwise_cpu() {
    use crate::chain_kernels::{endpoint_events, endpoint_leaves, per_document};
    use crate::chain_log_product::log_product;
    let device = device();
    let call = with_bytes(documents(&[3, 2], 3, 4, 3, &device), 3);
    let condition = [ChainEvidence::hidden(3), ChainEvidence::hidden(2)];
    let mut bank = call.banks(&condition)[1].clone();
    let [documents, slots, tokens] = bank.potential.dims();
    let states = bank.table.dims()[2];
    // Cover a shifted term small enough to use the log-space repair, and an impossible byte.
    bank.table = bank.table.slice_assign([0..1, 0..1, 0..1], Tensor::full([1, 1, 1], -120.0, &device));
    bank.byte_law = bank.byte_law.take().map(|log| {
        ByteLaw::Dense(log.dense().slice_assign([1..2, 0..1, 0..1, 2..3],
            Tensor::full([1, 1, 1, 1], f32::NEG_INFINITY, &device)))
    });
    let single = [point(0, 0)];
    let impossible = [point(0, 2)];
    let several = [point(2, 0), point(2, 1), point(1, 0)];
    let entries: [crate::chain_kernels::AliasEntry; 6] = [
        (0, 0, &single, false), (1, 1, &single, true), (0, 1, &several, false),
        (1, 0, &impossible, false), (0, 2, &[], false), (1, 1, &single, false),
    ];
    for temperature in [1.0, 0.37] {
        bank.byte_temperature = temperature;
        bank.byte_sum = (temperature != 1.0).then(|| Tensor::full([documents, slots, tokens], 0.13, &device));
        let (events, _, _) = endpoint_events(&bank, &entries);
        let owners = entries.iter().map(|entry| entry.0).collect::<Vec<_>>();
        let (events, flat) = per_document(events, &owners, documents, f32::NEG_INFINITY);
        let depth = events.dims()[1];
        let rows = crate::plan::int(entries.iter().map(|&(d, s, _, _)| (d * slots + s) as i32).collect(),
            [entries.len()], &device);
        let expected = log_product(events, bank.table.clone()).reshape([documents * depth, states]).select(0, flat)
            - bank.normaliser.clone().reshape([documents * slots, states]).select(0, rows);
        let bits = |tensor| values(tensor).into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(endpoint_leaves(&bank, &entries)), bits(expected));
    }
}

/// The whole chain's log partition per document with slot `s`'s inputs replaced by
/// `replacement`'s, from a forward sweep over every slot.
fn whole_chain(pass:&ConditionPass,replacement:&ChainInputs,s:usize)->Vec<f32> {
    use crate::chain_kernels::forward;
    let mut mixed=pass.inputs.clone();
    let [d,_,states]=mixed.leaves[0].dims();
    let at=[0..d,s..s+1,0..states];
    for f in 0..CHAIN_FIELDS {
        mixed.leaves[f]=mixed.leaves[f].clone().slice_assign(at.clone(),replacement.leaves[f].clone().slice(at.clone()));
    }
    mixed.empty=mixed.empty.clone().slice_assign(at.clone(),replacement.empty.clone().slice(at.clone()));
    mixed.programs[s]=replacement.programs[s].clone();
    let intrinsic=pass.call.intrinsic();
    values(forward(&mixed,&intrinsic,&pass.call.transfer(&intrinsic),false).log_evidence)
}

/// Three documents of 3/2/3 slots with `bytes` bytes per token; endpoint alias sets at slots 0
/// and 1, excluded tuples make slots 1 and 2 program slots, slot 0 is plain.
fn program_case(bytes:usize)->(ChainCall,Vec<ChainEvidence>) {
    let call=documents(&[3,2,3],3,4,3,&device());
    let call=if bytes>1 {with_bytes(call,bytes)} else {call};
    let byte=bytes-1;
    let excluded=TupleSet{relations:vec![2],subjects:vec![[point(0,0),point(1,0)]],objects:vec![[point(2,0),point(0,0)]]};
    let mut condition=vec![ChainEvidence::hidden(3),ChainEvidence::hidden(2),ChainEvidence::hidden(3)];
    condition[0].fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    condition[0].fields[0][1]=FieldEvidence::EndpointValues(vec![point(0,0),point(0,byte),point(1,0)]);
    condition[1].fields[1][RELATION]=FieldEvidence::Values(vec![1]);
    condition[1].fields[1][3]=FieldEvidence::EndpointValues(vec![point(1,0),point(2,byte)]);
    condition[1].slot_absent=vec![Vec::new(),vec![excluded.clone()]];
    condition[2].fields[2][2]=FieldEvidence::Values(vec![1]);
    condition[2].slot_absent=vec![Vec::new(),Vec::new(),vec![excluded]];
    (call,condition)
}

/// Every slot's replacement partition of several variants in one pass (plain slots and program
/// slots with byte aliases, taken together) equals the whole chain's partition with that one
/// slot's inputs replaced.
#[test]
fn replacement_partitions_equal_the_whole_chain_with_one_slot_replaced_cpu(){
    let (call,condition)=program_case(3);
    let pass=call.condition_pass(&condition);
    // Replacements: more fields revealed (alias sets at slots 0 and 2), and fields hidden.
    let mut revealed=condition.clone();
    revealed[2].fields[0][RELATION]=FieldEvidence::Values(vec![2]);
    revealed[2].fields[0][4]=FieldEvidence::EndpointValues(vec![point(2,1),point(0,0)]);
    revealed[0].fields[2][RELATION]=FieldEvidence::Values(vec![1]);
    revealed[0].fields[2][2]=FieldEvidence::EndpointValues(vec![point(1,2)]);
    let mut hidden=condition.clone();
    hidden[0].fields[0][RELATION]=FieldEvidence::Hidden;
    hidden[1].fields[1][RELATION]=FieldEvidence::Hidden;
    let variants=[revealed,hidden,condition.clone()].map(|other|pass.call.inputs(&other,&condition));
    for replacement in &variants {
        assert!(replacement.programs.iter().filter(|program|program.is_some()).count()>=2,"program slots taken together");
    }
    let slots=vec![vec![0,1,2];variants.len()];
    let (_,masses)=pass.replacement_partitions(&pass.forward,pass.right(),&variants,&slots,None);
    for (variant,(replacement,masses)) in variants.iter().zip(&masses).enumerate() {
        for s in 0..3 {
            let z=whole_chain(&pass,replacement,s);
            for (document,_) in call.counts.iter().enumerate().filter(|&(_,&count)|s<count) {
                near(&[masses[document*3+s] as f32],&[z[document]],&format!("variant {variant}, slot {s} of document {document}"));
            }
        }
    }
}

/// Inputs rebuilt only at the changed field (a held law, rows hidden or revealed there) equal
/// the inputs built whole: leaves, EMPTY leaves, and the whole chain's partition.
#[test]
fn inputs_rebuilt_at_one_field_equal_inputs_built_whole_cpu(){
    use crate::chain_kernels::forward;
    for (bytes,fields) in [(3,vec![RELATION]),(1,(0..CHAIN_FIELDS).collect())] {
        let (call,condition)=program_case(bytes);
        let pass=call.condition_pass(&condition);
        let held=held_rows(&pass.call);
        let intrinsic=pass.call.intrinsic();let transfer=pass.call.transfer(&intrinsic);
        for field in fields {
            let held_call=pass.call.held_field(&held,field);
            let mut hidden=condition.clone();hidden[0].fields[0][field]=FieldEvidence::Hidden;hidden[1].fields[1][field]=FieldEvidence::Hidden;
            let mut revealed=condition.clone();
            revealed[2].fields[1][field]=if field==RELATION {FieldEvidence::Values(vec![2])} else {FieldEvidence::EndpointValues(vec![point(1,0)])};
            for (variant,evidence) in [condition.clone(),hidden,revealed].iter().enumerate() {
                let at=pass.inputs_at(&held_call,field,evidence);
                let whole=held_call.inputs(evidence,&condition);
                let what=|part:&str|format!("{part}, field {field}, variant {variant}, {bytes} bytes");
                for f in 0..CHAIN_FIELDS {near(&values(at.leaves[f].clone()),&values(whole.leaves[f].clone()),&what(&format!("leaf {f}")));}
                near(&values(at.empty.clone()),&values(whole.empty.clone()),&what("EMPTY leaf"));
                near(&values(forward(&at,&intrinsic,&transfer,false).log_evidence),&values(forward(&whole,&intrinsic,&transfer,false).log_evidence),
                    &what("partition"));
            }
        }
    }
}

fn dense_proposal_probability(pass:&ConditionPass,d:usize,s:usize,field:usize,event:&FieldEvidence)->f64 {
    let (relation,aliases)=pass.swept_posterior();
    match event {
        FieldEvidence::Values(values)=>{
            let value=if field==RELATION {values[0]}else{pass.call.no_relation};
            host(relation.clone().slice([d..d+1,s..s+1,value..value+1]))[0]
        }
        FieldEvidence::EndpointValues(points)=>{
            let data=&aliases[field-1];
            let bytes=data.dims()[3];
            let row=host(data.clone().slice([d..d+1,s..s+1]));
            sum_log_weights(points.iter().map(|point|row[point.token*bytes+point.byte_offset]))
        }
        FieldEvidence::Hidden=>unreachable!("a drawn value"),
    }
}

#[test]
fn wave4a_sampled_event_scores_skip_padding_only_calls_cpu() {
    let call=documents(&[0],1,4,3,&Device::cpu());
    let pass=call.condition_pass(&[ChainEvidence::hidden(0)]);
    let draw=ChainSample{documents:vec![DocumentSample{count:0,facts:Vec::new(),endpoints:Vec::new()}]};
    let before=dre_core::profile::host_readback_counts().calls;
    let scores=call.proposal_log_probabilities(&pass,&draw);
    assert_eq!(scores.len(),1);
    assert!(scores[0].is_empty());
    assert_eq!(dre_core::profile::host_readback_counts().calls,before);
    assert!(pass.swept.get().is_none());
}

#[test]
fn selected_proposal_scores_reuse_cached_events_for_dependence_cpu() {
    let (call,condition)=program_case(1);
    let pass=call.condition_pass(&condition);
    let draw=call.sample(&pass,&ChainUniforms::from_seed(3,call.documents()));
    let (document,slot,field)=condition.iter().enumerate().find_map(|(d,evidence)|{
        evidence.fields.iter().enumerate().find_map(|(slot,fields)|{
            fields.iter().position(|field|matches!(field,FieldEvidence::Hidden))
                .map(|field|(d,slot,field))
        })
    }).expect("one hidden field");
    let mut requested=vec![Vec::new();condition.len()];
    let readbacks=||dre_core::profile::host_readback_counts().calls;
    let before=readbacks();
    assert!(call.proposal_log_probabilities_for_fields(&pass,&draw,&requested).iter().flatten().flatten().all(Option::is_none));
    assert_eq!(readbacks(),before);
    assert!(pass.swept.get().is_none());

    requested[document].push(FieldRef{slot,field});
    let selected=call.proposal_log_probabilities_for_fields(&pass,&draw,&requested);
    assert_eq!(readbacks()-before,1);
    let before=readbacks();
    let delta=call.dependence(&pass,&draw,&requested);
    assert_eq!(readbacks()-before,1,"dependence reads both partitions together");
    assert_eq!(delta[document].len(),1);

    let full=call.proposal_log_probabilities(&pass,&draw);
    assert_eq!(selected[document][slot][field],full[document][slot][field]);
    assert_eq!(selected.iter().flatten().flatten().filter(|score|score.is_some()).count(),1);
    let event=pass.proposal_event(document,slot,field,&draw.documents[document]);
    let expected=dense_proposal_probability(&pass,document,slot,field,&event);
    near(&[selected[document][slot][field].unwrap() as f32],&[expected as f32],"selected canonical event");
}

#[test]
fn wave4a_sampled_event_scores_and_dependence_match_dense_alias_laws_cpu() {
    let device=Device::cpu();
    device.seed(41);
    let (context,reference,mut heads)=packed_alias_case(&device);
    let [_,slots,bytes]=heads.byte_conditionals.queries.dims();
    let tokens=context.none+1;
    heads.byte_conditionals.queries=Tensor::zeros([4,slots,bytes],&device);
    heads.byte_conditionals.source=Tensor::zeros([1,tokens,bytes],&device);
    let circuit=ChainCircuitConfig::new(2).with_states(4).with_gate_groups(2).init(&device);
    let readbacks=||dre_core::profile::host_readback_counts().calls;
    for temperature in [1.0f32,0.1] {
        // Keep the tempered token potentials uniform so the same fixed uniforms visit a
        // shared raw boundary and positive NONE at both temperatures.
        let prior=(0..tokens).map(|token|context.token_offsets[0].get(token).and_then(Option::as_ref)
            .map_or(0.0,|t|(1.0-temperature)*(t.valid_offsets.len() as f32).ln())).collect::<Vec<_>>();
        heads.endpoint_log_potential=std::array::from_fn(|_|float(prior.repeat(slots),[1,slots,tokens],&device));
        let call=circuit.call(&context,&heads,temperature);
        let mut condition=vec![ChainEvidence::hidden(3),ChainEvidence::hidden(2)];
        condition[1].fields[1][RELATION]=FieldEvidence::Values(vec![0]);
        let pass=call.condition_pass(&condition);
        let mut uniforms=ChainUniforms{documents:call.documents().iter().map(|doc|
            vec![0.1;ChainUniforms::per_document(doc.slots.len())]).collect()};
        uniforms.documents[0][1+24]=0.99; // slot 1 is EMPTY
        uniforms.documents[0][1+12]=0.9; // slot 0 subject start chooses the last byte of token zero
        uniforms.documents[0][1+13]=0.99; // slot 0 subject end chooses positive NONE
        let draw=call.sample(&pass,&uniforms);
        assert_eq!(draw.documents[0].endpoints[0][0],point(0,2));
        assert_eq!(draw.documents[0].endpoints[0][1],point(context.none,0));
        assert_eq!(draw.documents[0].facts[1][RELATION],heads.no_relation);
        assert_eq!(call.sample(&pass,&uniforms),draw);

        let raw_event=|d:usize,s:usize,field:usize| {
            let value=draw.documents[d].facts[s][field];
            if field==RELATION {return FieldEvidence::Values(vec![value]);}
            if value>context.none {return FieldEvidence::Values(vec![pass.call.potentials[field].dims()[2]]);}
            let document=&call.documents()[d];
            let owner=document.row*slots+document.slots[s];
            let point=draw.documents[d].endpoints[s][field-1];
            let canonical=if value==context.none {reference.none_index(owner)} else {
                reference.boundary_index(owner,context.raw_offset(document.row,point).unwrap()).unwrap()
            };
            let layout=pass.call.endpoint_layout.as_ref().unwrap();
            FieldEvidence::EndpointValues(reference.aliases(owner,canonical).iter().map(|&point|
                layout.point(d,point).expect("a legal compact alias")).collect())
        };
        assert_eq!(raw_event(0,0,1),FieldEvidence::EndpointValues(vec![point(0,2),point(1,0)]));
        let _=pass.swept_posterior();
        let before=readbacks();
        let actual=call.proposal_log_probabilities(&pass,&draw);
        assert_eq!(readbacks()-before,1,"all proposal scores share a readback");
        let before=readbacks();
        assert_eq!(call.proposal_log_probabilities(&pass,&draw),actual);
        assert_eq!(readbacks(),before,"the same draw uses the cached scores");
        assert!(pass.scored.borrow().as_ref().is_some_and(|scored|scored.sample==draw));
        for (d,document) in actual.iter().enumerate() {
            for (s,scores) in document.iter().enumerate() {
                for (field,score) in scores.iter().enumerate() {
                    if condition[d].fields[s][field]!=FieldEvidence::Hidden {
                        assert_eq!(*score,None);
                        continue;
                    }
                    let expected=dense_proposal_probability(&pass,d,s,field,&raw_event(d,s,field));
                    near(&[score.unwrap() as f32],&[expected as f32],"drawn canonical event");
                }
            }
        }
        assert_eq!(actual[0][1],[actual[0][1][RELATION];CHAIN_FIELDS],"EMPTY endpoint scores are relation mass");

        let candidates=vec![vec![FieldRef{slot:0,field:1},FieldRef{slot:1,field:RELATION},FieldRef{slot:1,field:2}],
            vec![FieldRef{slot:0,field:1},FieldRef{slot:1,field:4}]];
        let before=readbacks();
        let delta=call.dependence(&pass,&draw,&candidates);
        assert_eq!(readbacks()-before,1,"dependence reads joint and replacement partitions together");
        let mut joint=pass.condition.clone();
        for (d,fields) in candidates.iter().enumerate() {
            for at in fields {joint[d].fields[at.slot][at.field]=raw_event(d,at.slot,at.field);}
        }
        let joint_mass=host(ConditionPass::new(pass.call.clone(),&joint,&pass.condition,&[]).forward.log_evidence);
        for (d,fields) in candidates.iter().enumerate() {
            for (i,at) in fields.iter().enumerate() {
                let mut rest=joint.clone();
                rest[d].fields[at.slot][at.field]=pass.condition[d].fields[at.slot][at.field].clone();
                let rest_mass=host(ConditionPass::new(pass.call.clone(),&rest,&pass.condition,&[]).forward.log_evidence);
                let alone=dense_proposal_probability(&pass,d,at.slot,at.field,&raw_event(d,at.slot,at.field));
                let expected=(joint_mass[d]-rest_mass[d]-alone).abs();
                near(&[delta[d][i] as f32],&[expected as f32],"drawn dependence");
                assert_eq!(delta[d][i]<0.05,expected<0.05,"strict reveal threshold at the incumbent setting");
            }
        }
        uniforms.documents[0][1+11]=0.55;
        uniforms.documents[0][1+12]=0.1;
        let other_draw=call.sample(&pass,&uniforms);
        assert_eq!(other_draw.documents[0].endpoints[0][0],point(1,0));
        let before=readbacks();
        let other_scores=call.proposal_log_probabilities(&pass,&other_draw);
        assert_eq!(readbacks()-before,1,"a new draw replaces the cached scores");
        assert_eq!(other_scores[0][0][1],actual[0][0][1],"both aliases score the same raw event");
    }
}

/// Scores' re-mask terms and dependence equal their definitions from whole inputs and the whole
/// chain with one slot replaced.
#[test]
fn scores_and_dependence_equal_whole_chain_references_cpu(){
    let (call,condition)=program_case(1);
    let pass=call.condition_pass(&condition);
    let sample=call.sample(&pass,&ChainUniforms::from_seed(3,call.documents()));
    let mut held=held_rows(&pass.call);
    for (d,s,f) in [(0,0,RELATION),(0,0,1),(1,1,3),(1,1,RELATION),(2,2,2),(2,0,4)] {held.held[d][s][f]=true;}
    let scores=call.held_log_probabilities(&pass,&held).unwrap();
    for field in 0..CHAIN_FIELDS {
        if !held.held.iter().flatten().any(|flags|flags[field]) {continue;}
        let held_call=pass.call.held_field(&held,field);
        let mut rest=condition.clone();
        for (d,doc) in rest.iter_mut().enumerate() {for (s,fields) in doc.fields.iter_mut().enumerate() {if held.held[d][s][field] {fields[field]=FieldEvidence::Hidden;}}}
        let (joint,other)=(held_call.inputs(&condition,&condition),held_call.inputs(&rest,&condition));
        for (d,count) in call.counts.iter().enumerate() {for s in 0..*count {
            if !held.held[d][s][field] {continue;}
            let expected=whole_chain(&pass,&joint,s)[d]-whole_chain(&pass,&other,s)[d];
            near(&[scores[d][s][field].unwrap() as f32],&[expected],&format!("re-mask ({d},{s}) field {field}"));
        }}
    }
    let candidates=vec![vec![FieldRef{slot:0,field:2},FieldRef{slot:2,field:RELATION},FieldRef{slot:1,field:1}],
        vec![FieldRef{slot:0,field:RELATION},FieldRef{slot:0,field:4}],vec![FieldRef{slot:1,field:2},FieldRef{slot:2,field:3}]];
    let dependence=call.dependence(&pass,&sample,&candidates);
    let mut all=condition.clone();
    for (d,list) in candidates.iter().enumerate() {for at in list {all[d].fields[at.slot][at.field]=pass.proposal_event(d,at.slot,at.field,&sample.documents[d]);}}
    let joint=ConditionPass::new(pass.call.clone(),&all,&condition,&[]);
    let log_z=values(joint.forward.log_evidence.clone());
    for (d,list) in candidates.iter().enumerate() {for (i,at) in list.iter().enumerate() {
        let mut rest=all.clone();
        for (e,others) in candidates.iter().enumerate() {for other in others.iter().filter(|other|other.field==at.field) {
            rest[e].fields[other.slot][at.field]=condition[e].fields[other.slot][at.field].clone();
        }}
        let denominator=whole_chain(&joint,&pass.call.inputs(&rest,&condition),at.slot)[d];
        let alone=dense_proposal_probability(&pass,d,at.slot,at.field,&all[d].fields[at.slot][at.field]) as f32;
        near(&[dependence[d][i] as f32],&[(log_z[d]-denominator-alone).abs()],&format!("dependence of ({d},{},{})",at.slot,at.field));
    }}
}

/// The toy's mass in f64 summed over its sequences inside `evidence` and accepted by `keep`.
fn enumerated(toy:&Toy,evidence:&ChainEvidence,keep:&dyn Fn(&[crate::chain_oracle::Tuple])->bool)->f64 {
    toy.sequences().iter().filter(|s|Toy::contains(evidence,s)&&keep(s)).map(|s|toy.tree_probability(s)).sum::<f64>().ln()
}

/// β after slot `after` at `state` in f64: the mass of every continuation inside `evidence` from
/// that state, by enumeration of the later slots' tuples with the toy's explicit matrices.
fn enumerated_suffix(toy:&Toy,evidence:&ChainEvidence,after:usize,state:usize)->f64 {
    let (tuples,rest)=(toy.tuples(),toy.slots-after-1);
    let fits=|slot:usize,tuple:&crate::chain_oracle::Tuple|evidence.fields[slot].iter().enumerate()
        .all(|(field,value)|match value {FieldEvidence::Values(values)=>values.contains(&tuple[field]),_=>true});
    let mut total=0.0;
    for code in 0..tuples.len().pow(rest as u32) {
        let tail=(0..rest).map(|k|tuples[code/tuples.len().pow(k as u32)%tuples.len()]).collect::<Vec<_>>();
        if !tail.iter().enumerate().all(|(k,tuple)|fits(after+1+k,tuple)) {continue;}
        let mut message=vec![0.0;toy.states];message[state]=1.0;
        for (k,tuple) in tail.iter().enumerate() {
            message=toy.advance_roots(after+1+k,&message,tuple);
        }
        total+=message.iter().sum::<f64>();
    }
    total
}

/// The fault of snapshot 8166, document 16 (`invalid proposal or held-row scores`): at decoding
/// temperature 0.1 a revealed field's leaf lies `depth` nats down in one state group and 100 more
/// in the other, while the right message entering it favours that other group by about 100 nats
/// (gates that cost 100 nats to change group, and a later field 100 nats against the first
/// group). Linear f32 messages flushed that slot's right message to zero and every one left of
/// it, so the slots there had zero posteriors, −∞ replacement partitions and NaN re-mask scores.
/// Against f64 enumeration: log Z, every slot's right message (β after the slot) at every state,
/// every slot's relation and endpoint laws, the replacement partitions of held rows and their
/// re-mask scores, finite and equal to the oracle tolerance on log masses (relative 1e-5; a law
/// as log p + log Z, exactly zero where the law has no mass; a score to 1e-5 of its larger
/// partition). The posterior weight e^{scales − log Z} is f32 at |log Z| ≈ 200, so a law is
/// exact only to about that many ulps of log Z, as before this change.
#[test]
fn messages_keep_states_far_below_a_tempered_leaf_cpu(){
    for depth in [95.0,200.0] {far_below_leaf(depth);}
}

fn far_below_leaf(depth:f64) {
    let gamma=0.1;
    let mut toy=Toy::random(11,3,4,2,2,2,false).at_temperature(gamma);
    for slot in &mut toy.gates {for (g,row) in slot.iter_mut().enumerate() {for (c,gate) in row.iter_mut().enumerate() {
        *gate=if g==c {50.0} else {-50.0};
    }}}
    // Slot 1's subject start, value 0: leaf −depth in states 0 and 1, −depth − 100 in states 2 and 3.
    toy.potential[1][1]=vec![-depth-50.0,0.0];
    toy.table[1]=vec![vec![0.0,0.0,-50.0,-50.0],vec![-50.0,-50.0,0.0,0.0]];
    // Slot 2's object start, value 0: leaf −100 in states 0 and 1, −log 2 in states 2 and 3.
    toy.potential[3][2]=vec![0.0,50.0];
    toy.table[3]=vec![vec![-50.0,-50.0,0.0,0.0],vec![0.0,0.0,-50.0,-50.0]];
    let mut condition=ChainEvidence::hidden(3);
    for (slot,field,value) in [(0,RELATION,1),(0,2,1),(1,RELATION,1),(1,1,0),(2,RELATION,1),(2,3,0)] {
        condition.fields[slot][field]=FieldEvidence::Values(vec![value]);
    }
    let call=toy.call(&device());
    let pass=call.condition_pass(std::slice::from_ref(&condition));
    let mut failures=Vec::new();
    let mut check=|what:String,actual:f64,expected:f64,tolerance:f64|{
        let equal=if expected==f64::NEG_INFINITY {actual==expected} else {actual.is_finite()&&(actual-expected).abs()<=tolerance};
        if !equal {failures.push(format!("depth {depth}: {what}: {actual} vs {expected}"));}
    };
    let log_z=enumerated(&toy,&condition,&|_|true);
    let relative=|expected:f64|1e-5*expected.abs().max(1.0);
    check("log Z".into(),f64::from(values(pass.forward.log_evidence.clone())[0]),log_z,relative(log_z));
    for (slot,message) in pass.right().iter().enumerate() {
        let right=values(crate::chain_kernels::log_masses(message.clone()));
        for (state,&actual) in right.iter().enumerate() {
            let expected=enumerated_suffix(&toy,&condition,slot,state).ln();
            check(format!("β after slot {slot}, state {state}"),f64::from(actual),expected,relative(expected));
        }
    }
    let (relation_law,alias_laws)=pass.swept_posterior().clone();
    let relation_law=host(relation_law);
    let alias_laws=alias_laws.map(host);
    let width=toy.width();
    for slot in 0..3 {
        for relation in 0..2 {
            let expected=enumerated(&toy,&condition,&|s|s[slot][0]==relation)-log_z;
            check(format!("slot {slot} relation {relation}"),relation_law[slot*2+relation],expected,relative(log_z));
        }
        for field in 1..CHAIN_FIELDS {for value in 0..width {
            let expected=enumerated(&toy,&condition,&|s|s[slot][0]!=0&&s[slot][field]==value)-log_z;
            check(format!("slot {slot} field {field} value {value}"),alias_laws[field-1][slot*width+value],expected,relative(log_z));
        }}
    }
    // Held laws near the call's (0.9 of each potential plus 1, after the temperature), on every
    // revealed field but slot 1's subject start.
    let held_at=[(0,RELATION),(0,2),(1,RELATION),(2,RELATION),(2,3)];
    let shift=|tensor:&Tensor<3>|tensor.clone()*(0.9*gamma)+gamma;
    let mut held=HeldRows{relation:shift(&pass.call.potentials[RELATION]),endpoints:std::array::from_fn(|f|shift(&pass.call.potentials[f+1])),
        byte_queries:std::array::from_fn(|_|Tensor::zeros([1,3,1],&device())),held:vec![vec![[false;CHAIN_FIELDS];3]],byte_sums:None};
    for &(slot,field) in &held_at {held.held[0][slot][field]=true;}
    let scores=call.held_log_probabilities(&pass,&held).unwrap();
    for field in [RELATION,2,3] {
        let held_call=pass.call.held_field(&held,field);
        let mut rest=condition.clone();
        for &(slot,f) in &held_at {if f==field {rest.fields[slot][field]=FieldEvidence::Hidden;}}
        let variants=[pass.inputs_at(&held_call,field,std::slice::from_ref(&condition)),
            pass.inputs_at(&held_call,field,std::slice::from_ref(&rest))];
        let slots=held_at.iter().filter(|&&(_,f)|f==field).map(|&(slot,_)|slot).collect::<Vec<_>>();
        let (_,masses)=pass.replacement_partitions(&pass.forward,pass.right(),&variants,&[slots.clone(),slots],None);
        for &(slot,_) in held_at.iter().filter(|&&(_,f)|f==field) {
            let mut replaced=toy.clone();
            replaced.potential[field][slot]=toy.potential[field][slot].iter().map(|p|0.9*p+1.0).collect();
            let mut hidden=condition.clone();hidden.fields[slot][field]=FieldEvidence::Hidden;
            let (joint,other)=(enumerated(&replaced,&condition,&|_|true),enumerated(&replaced,&hidden,&|_|true));
            check(format!("joint partition of ({slot},{field})"),masses[0][slot],joint,relative(joint));
            check(format!("other partition of ({slot},{field})"),masses[1][slot],other,relative(other));
            check(format!("re-mask score of ({slot},{field})"),scores[0][slot][field].unwrap(),joint-other,relative(joint.abs().max(other.abs())));
        }
    }
    assert!(failures.is_empty(),"{}",failures.join("\n"));
}

/// Leaf normalisers whose every value term lies far below `log_product`'s shifts. In states 1 and
/// 3 the subject start's table column holds `depth` nats between its two values and both slots'
/// tempered potentials hold `depth` the other way; relations 1 and 2 likewise. So every term
/// a + b of those states sits `depth` nats below max_v a + max_v b while the states' leaves are
/// ordinary (−log 2): a product shifted only by the row and column maxima loses them in f32
/// (about 87 nats, 103 with subnormals), N = −∞ and the leaf +∞, or the relation's n⁺ off by
/// about `depth` with nothing raised. Against f64 enumeration of a two-slot toy at decoding
/// temperature 0.1: every field's normaliser (N, n⁺ and N₁ of the relation), the leaves and EMPTY
/// leaves, log Z, the posterior laws of every slot (`log_product_derivative` of the hidden fields)
/// and ∂log Z/∂ψ, ∂log Z/∂log π against central differences of the enumerated log Z.
#[test]
fn leaf_normalisers_keep_terms_far_below_both_shifts_cpu(){far_apart_cases(&device());}

#[test]
fn leaf_normalisers_keep_terms_far_below_both_shifts_gpu(){far_apart_cases(&dre_core::gpu_device());}

fn far_apart_cases(device:&Device) {
    let failures=[95.0,200.0].into_iter().flat_map(|depth|far_apart_terms(device,depth)).collect::<Vec<_>>();
    assert!(failures.is_empty(),"{} failures\n{}",failures.len(),failures.join("\n"));
}

/// The mismatches of one depth.
fn far_apart_terms(device:&Device,depth:f64)->Vec<String> {
    fn host<const D:usize>(x:Tensor<D>)->Vec<f64> {x.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()}
    fn lse(terms:impl Iterator<Item=f64>)->f64 {
        let terms=terms.collect::<Vec<_>>();
        let top=terms.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        if top==f64::NEG_INFINITY {top} else {top+terms.iter().map(|t|(t-top).exp()).sum::<f64>().ln()}
    }
    let gamma=0.1;
    let mut toy=Toy::random(23,2,4,2,3,2,false).at_temperature(gamma);
    for state in [1,3] {
        (toy.table[1][0][state],toy.table[1][1][state])=(-depth,0.0);
        (toy.table[RELATION][1][state],toy.table[RELATION][2][state])=(-depth,0.0);
    }
    for slot in 0..2 {
        toy.potential[1][slot]=vec![0.0,-depth];
        (toy.potential[RELATION][slot][1],toy.potential[RELATION][slot][2])=(0.0,-depth);
    }
    // Slot 0 holds relation 1 and subject start 1 (the far states' value); slot 1 is hidden.
    let mut condition=ChainEvidence::hidden(2);
    condition.fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    condition.fields[0][1]=FieldEvidence::Values(vec![1]);
    let (states,relations,width)=(toy.states,toy.relations(),toy.width());
    let call=toy.call(device);
    let mut failures=Vec::new();
    let mut check=|what:String,actual:f64,expected:f64,tolerance:f64|{
        let equal=if expected==f64::NEG_INFINITY {actual==expected} else {actual.is_finite()&&(actual-expected).abs()<=tolerance};
        if !equal {failures.push(format!("depth {depth}: {what}: {actual} vs {expected}"));}
    };
    let relative=|expected:f64|1e-5*expected.abs().max(1.0);
    // Normalisers: N(q,z) = log Σ_v e^{a + b}; the relation's n⁺ = N_γ⁺ − N₁⁺ + N₁ and N₁.
    let banks=call.banks(std::slice::from_ref(&condition));
    let normaliser=|field:usize,slot:usize,state:usize,scale:f64,values:&dyn Fn(usize)->bool|
        lse((0..toy.potential[field][slot].len()).filter(|&v|values(v)).map(|v|toy.potential[field][slot][v]*scale+toy.table[field][v][state]));
    for field in 0..CHAIN_FIELDS {
        let actual=host(banks[field].normaliser.clone());
        let all=banks[field].empty_normaliser.clone().map(host);
        for slot in 0..2 {for state in 0..states {
            let at=slot*states+state;
            let expected=if field==RELATION {
                normaliser(field,slot,state,1.0,&|r|r!=0)-normaliser(field,slot,state,gamma,&|r|r!=0)+normaliser(field,slot,state,gamma,&|_|true)
            } else {normaliser(field,slot,state,1.0,&|_|true)};
            check(format!("field {field} slot {slot} state {state} normaliser"),actual[at],expected,relative(expected));
            if let Some(all)=&all {
                let expected=normaliser(field,slot,state,gamma,&|_|true);
                check(format!("slot {slot} state {state} N₁"),all[at],expected,relative(expected));
            }
        }}
    }
    // Leaves: a revealed set's log mass, a hidden relation's log P(fact), a hidden endpoint's 0.
    let pass=call.condition_pass(std::slice::from_ref(&condition));
    for field in 0..CHAIN_FIELDS {
        let leaves=host(pass.inputs.leaves[field].clone());
        for slot in 0..2 {for state in 0..states {
            let expected=match (&condition.fields[slot][field],field) {
                (FieldEvidence::Values(values),_)=>values.iter().map(|&v|toy.leaf(slot,field,state,v)).sum::<f64>().ln(),
                (_,RELATION)=>(1..relations).map(|r|toy.leaf(slot,RELATION,state,r)).sum::<f64>().ln(),
                _=>0.0,
            };
            check(format!("field {field} slot {slot} state {state} leaf"),leaves[slot*states+state],expected,relative(expected));
        }}
    }
    let empty=host(pass.inputs.empty.clone());
    for state in 0..states {
        check(format!("slot 0 state {state} EMPTY leaf"),empty[state],f64::NEG_INFINITY,0.0);
        let expected=toy.leaf(1,RELATION,state,0).ln();
        check(format!("slot 1 state {state} EMPTY leaf"),empty[states+state],expected,relative(expected));
    }
    let log_z=enumerated(&toy,&condition,&|_|true);
    check("log Z".into(),f64::from(values(pass.forward.log_evidence.clone())[0]),log_z,relative(log_z));
    // Posterior laws as probabilities: a lost state takes its whole share away.
    let (relation_law,alias_laws)=pass.swept_posterior().clone();
    let relation_law=host(relation_law);
    let alias_laws=alias_laws.map(host);
    for slot in 0..2 {
        for relation in 0..relations {
            let expected=(enumerated(&toy,&condition,&|s|s[slot][0]==relation)-log_z).exp();
            check(format!("slot {slot} relation {relation} law"),relation_law[slot*relations+relation].exp(),expected,1e-4);
        }
        for field in 1..CHAIN_FIELDS {for value in 0..width {
            let expected=(enumerated(&toy,&condition,&|s|s[slot][0]!=0&&s[slot][field]==value)-log_z).exp();
            check(format!("slot {slot} field {field} value {value} law"),alias_laws[field-1][slot*width+value].exp(),expected,1e-4);
        }}
    }
    // ∂log Z against central differences of the enumerated f64 log Z.
    let mut attached=toy.call(&device.clone().autodiff());
    attached.potentials=attached.potentials.clone().map(|t|t.require_grad());
    attached.tables=attached.tables.clone().map(|t|t.require_grad());
    let grads=attached.log_evidence(std::slice::from_ref(&condition)).sum().backward();
    let step=1e-4;
    let difference=|moved:&dyn Fn(&mut Toy,f64)|{
        let at=|delta:f64|{let mut toy=toy.clone();moved(&mut toy,delta);enumerated(&toy,&condition,&|_|true)};
        (at(step)-at(-step))/(2.0*step)
    };
    for field in 0..CHAIN_FIELDS {
        let potential=host(attached.potentials[field].grad(&grads).expect("potential gradient"));
        let classes=toy.potential[field][0].len();
        for slot in 0..2 {for value in 0..classes {
            let expected=difference(&|toy,delta|toy.potential[field][slot][value]+=delta);
            check(format!("∂/∂ψ field {field} slot {slot} value {value}"),potential[slot*classes+value],expected,2e-4+1e-3*expected.abs());
        }}
        let table=host(attached.tables[field].grad(&grads).expect("table gradient"));
        for value in 0..classes {for state in 0..states {
            let expected=difference(&|toy,delta|toy.table[field][value][state]+=delta);
            check(format!("∂/∂log π field {field} value {value} state {state}"),table[value*states+state],expected,2e-4+1e-3*expected.abs());
        }}
    }
    failures
}

/// A pass's posterior and β messages come from its kept forward sweep and one differentiating
/// backward sweep: bitwise the separate sweeps they replaced (`log_posteriors` of the condition
/// under itself, a plain backward sweep), on plain and program slots, at the call's temperature
/// and at 1, whichever of the two is asked first.
#[test]
fn pass_posterior_and_messages_equal_their_own_sweeps_cpu(){
    for bytes in [1,3] {for unit in [false,true] {for posterior_first in [true,false] {
        let (call,condition)=program_case(bytes);
        let call=if unit {call.untempered()} else {call};
        let what=|part:&str|format!("{part}: {bytes} bytes, untempered {unit}, posterior first {posterior_first}");
        let pass=call.condition_pass(&condition);
        let own=backward(&pass.inputs,&pass.call.intrinsic(),&pass.transfer,&pass.forward,None).empty_beta;
        if !posterior_first {let _=pass.right();}
        let (relation,aliases)=pass.swept_posterior().clone();
        let (_,expected,expected_aliases)=call.without_autodiff().log_posteriors_between(&condition,&condition,None,None);
        assert_eq!(values(relation),values(expected),"{}",what("relation law"));
        for (f,(law,expected)) in aliases.into_iter().zip(expected_aliases).enumerate() {
            assert_eq!(values(law),values(expected),"{}",what(&format!("alias law {f}")));
        }
        let right=pass.right();
        assert_eq!(right.len(),own.len());
        for (slot,((b,s),(eb,es))) in right.iter().zip(&own).enumerate() {
            assert_eq!(values(b.clone()),values(eb.clone()),"{}",what(&format!("β at slot {slot}")));
            assert_eq!(values(s.clone()),values(es.clone()),"{}",what(&format!("β scale at slot {slot}")));
        }
    }}}
}

/// A posterior sweep forms no gate derivatives (`Differentiate::posterior`) and keeps its leaf,
/// EMPTY and entry derivatives as log masses: their exponentials are those of the sweep that forms
/// the gate derivatives, and its β messages are bitwise that sweep's, on plain and program slots
/// with alias sets.
#[test]
fn posterior_sweep_keeps_the_full_sweep_derivatives_as_logs_cpu(){
    use crate::chain_kernels::Differentiate;
    for bytes in [1,3] {
        let (call,condition)=program_case(bytes);
        let pass=call.condition_pass(&condition);
        let sweep=|posterior:bool|backward(&pass.inputs,&pass.call.intrinsic(),&pass.transfer,&pass.forward,Some(Differentiate{posterior,flows:false}));
        let (full,posterior)=(sweep(false),sweep(true));
        let what=|part:String|format!("{part}, {bytes} bytes");
        for ((b,s),(eb,es)) in posterior.empty_beta.iter().zip(&full.empty_beta) {
            assert_eq!(values(b.clone()),values(eb.clone()),"{}",what("β".into()));
            assert_eq!(values(s.clone()),values(es.clone()),"{}",what("β scale".into()));
        }
        let (mut full,mut posterior)=(full.derivatives.unwrap(),posterior.derivatives.unwrap());
        assert!(full.gates.is_some()&&full.initial_gates.is_some()&&posterior.gates.is_none()&&posterior.initial_gates.is_none());
        let same_mass=|log:Vec<f32>,linear:Vec<f32>,part:String|{
            assert_eq!(log.len(),linear.len(),"{}",what(part.clone()));
            for (l,p) in log.iter().zip(&linear) {
                assert!((l.exp()-p).abs()<=1e-6+1e-5*p.abs(),"{}: e^{l} vs {p}",what(part.clone()));
            }
        };
        same_mass(values(posterior.empty),values(full.empty),"EMPTY".into());
        let mut entries=0;
        for f in 0..CHAIN_FIELDS {
            same_mass(values(posterior.leaves[f].clone()),values(full.leaves[f].clone()),format!("leaf {f}"));
            let mut same=|a:Option<Tensor<2>>,b:Option<Tensor<2>>,part:&str|{
                assert_eq!(a.is_some(),b.is_some(),"{}",what(format!("{part} {f}")));
                if let (Some(a),Some(b))=(a,b) {entries+=1;same_mass(values(a),values(b),format!("{part} {f}"));}
            };
            same(posterior.values[f].take().map(|v|v.derivative),full.values[f].take().map(|v|v.derivative),"value");
            same(posterior.complements[f].take().map(|c|c.derivative),full.complements[f].take().map(|c|c.derivative),"complement");
            same(posterior.endpoint_values[f].take().map(|c|c.derivative),full.endpoint_values[f].take().map(|c|c.derivative),"endpoint value");
            same(posterior.endpoint_complements[f].take().map(|c|c.derivative),full.endpoint_complements[f].take().map(|c|c.derivative),"alias set");
        }
        assert!(entries>0,"the case has entry derivatives");
    }
}

/// (name, condition, target ⊇ condition) on documents of 3/2/3 slots (document 1 padded) with
/// three bytes per token: alias sets at subject fields, at object fields, at both among hidden
/// fields, and the last case with an excluded tuple making slot 1 a program slot, so alias sets
/// sit in a plain slot and in a program slot of one call.
fn alias_cases()->Vec<(&'static str,Vec<ChainEvidence>,Vec<ChainEvidence>)> {
    let hidden=||vec![ChainEvidence::hidden(3),ChainEvidence::hidden(2),ChainEvidence::hidden(3)];
    let alias=|points:&[(usize,usize)]|FieldEvidence::EndpointValues(points.iter().map(|&(token,byte)|point(token,byte)).collect());
    let mut out=Vec::new();
    for (name,fields) in [("subject",[1,2]),("object",[3,4])] {
        let mut condition=hidden();
        condition[0].fields[0][RELATION]=FieldEvidence::Values(vec![1]);
        condition[0].fields[0][fields[0]]=alias(&[(0,0),(0,2),(1,1)]);
        condition[2].fields[1][fields[1]]=alias(&[(2,0),(1,2)]);
        condition[1].fields[0][RELATION]=FieldEvidence::Values(vec![2]);
        let mut target=condition.clone();
        target[0].fields[2][fields[0]]=alias(&[(1,0)]);
        target[1].fields[1][fields[1]]=alias(&[(0,1),(2,2)]);
        target[2].fields[1][RELATION]=FieldEvidence::Values(vec![1]);
        out.push((name,condition,target));
    }
    let mut both=hidden();
    both[0].fields[0][RELATION]=FieldEvidence::Values(vec![1]);
    for (field,points) in [(1,&[(0,0),(1,1)][..]),(2,&[(2,0)][..]),(3,&[(1,0),(1,2)][..]),(4,&[(0,1),(2,1),(2,2)][..])] {
        both[0].fields[0][field]=alias(points);
    }
    both[2].fields[2][1]=alias(&[(0,2)]);
    both[2].fields[2][4]=alias(&[(1,1),(2,0)]);
    let mut target=both.clone();
    target[1].fields[0][3]=alias(&[(2,1)]);
    target[0].fields[1][2]=alias(&[(0,0),(1,0)]);
    out.push(("both",both.clone(),target.clone()));
    let excluded=TupleSet{relations:vec![2],subjects:vec![[point(0,0),point(1,0)]],objects:vec![[point(2,0),point(0,0)]]};
    let (mut condition,mut target)=(both,target);
    for evidence in [&mut condition,&mut target] {
        evidence[1].slot_absent=vec![Vec::new(),vec![excluded.clone()]];
        evidence[0].fields[1][1]=alias(&[(1,2)]);
    }
    out.push(("program slot",condition,target));
    out
}

/// Every quantity alias-set leaves reach, labelled, under the path `ALIAS_PROGRAMS` selects, at
/// decoding temperature `temperature` (below 1 the relation leaf is split: EMPTY against a fact at
/// temperature 1): the event NLL and log Z with every input's gradient, the own posterior (log Z,
/// relation and alias laws), the held relation laws, scores and dependence; and `seeds` draws.
fn alias_quantities(device:&Device,condition:&[ChainEvidence],target:&[ChainEvidence],temperature:f32,seeds:u64)->(Vec<(String,Vec<f32>)>,Vec<ChainSample>) {
    fn grad<const D:usize>(tensor:&Tensor<D>,grads:&burn::tensor::Gradients)->Vec<f32> {
        tensor.grad(grads).map(values).unwrap_or_else(||vec![0.0;tensor.dims().iter().product()])
    }
    let mut out:Vec<(String,Vec<f32>)>=Vec::new();
    let mut call=with_bytes(documents(&[3,2,3],3,4,3,&device.clone().autodiff()),3);
    call.temperature=temperature;
    call.potentials=call.potentials.map(|t|t.require_grad());
    call.tables=call.tables.map(|t|t.require_grad());
    call.gates=call.gates.require_grad();
    call.initial_gates=call.initial_gates.require_grad();
    call.byte_log_probabilities=call.byte_log_probabilities.map(|t|t.require_grad());
    {
        let soft=call.virtual_evidence.as_mut().unwrap();
        soft.values=soft.values.clone().map(|t|t.require_grad());
        let factors=soft.byte_factors.as_mut().unwrap().dense_mut();
        *factors=factors.clone().map(|t|t.require_grad());
    }
    let weights=Tensor::<1>::from_floats([0.7f32,-1.3,0.4].as_slice(),&call.gates.device());
    let (nll,log_z)=(call.event_nll(target,condition),call.log_evidence(target));
    out.push(("event NLL".into(),values(nll.clone())));
    out.push(("log Z".into(),values(log_z.clone())));
    let grads=((nll*weights.clone()).sum()+(log_z*weights).sum()*0.37).backward();
    let soft=call.virtual_evidence.as_ref().unwrap();
    for f in 0..CHAIN_FIELDS {
        out.push((format!("gradient of ψ {f}"),grad(&call.potentials[f],&grads)));
        out.push((format!("gradient of π {f}"),grad(&call.tables[f],&grads)));
        out.push((format!("gradient of soft evidence {f}"),grad(&soft.values[f],&grads)));
    }
    for f in 0..4 {
        out.push((format!("gradient of byte law {f}"),grad(&call.byte_log_probabilities[f],&grads)));
        out.push((format!("gradient of byte soft evidence {f}"),grad(&soft.byte_factors.as_ref().unwrap().dense()[f],&grads)));
    }
    out.push(("gradient of gates".into(),grad(&call.gates,&grads)));
    out.push(("gradient of initial gates".into(),grad(&call.initial_gates,&grads)));
    let plain=call.without_autodiff();
    let (z,relation,aliases)=plain.log_posteriors_between(target,target,None,None);
    out.push(("own posterior log Z".into(),values(z)));
    out.push(("own relation posterior".into(),values(relation.exp())));
    for (f,law) in aliases.into_iter().enumerate() {out.push((format!("own alias posterior {f}"),values(law.exp())));}
    let mut held=held_rows(&plain);
    let at=condition.iter().map(|evidence|vec![std::array::from_fn(|f|f==RELATION);evidence.fields.len()]).collect::<Vec<_>>();
    let laws=plain.condition_pass(condition).left_out_laws(&at,&held,usize::MAX).unwrap();
    for (field,relation,aliases) in laws {
        out.push((format!("held relation law {field}"),values(relation.exp())));
        for (f,law) in aliases.into_iter().enumerate() {out.push((format!("held alias law {field}/{f}"),values(law.exp())));}
    }
    let pass=plain.condition_pass(condition);
    let draws=(0..seeds).map(|seed|plain.sample(&pass,&ChainUniforms::from_seed(seed,plain.documents()))).collect::<Vec<_>>();
    for (d,evidence) in condition.iter().enumerate() {for s in 0..evidence.fields.len() {held.held[d][s][RELATION]=true;}}
    let proposals=plain.proposal_log_probabilities(&pass,&draws[0]);
    let holds=plain.held_log_probabilities(&pass,&held).unwrap();
    let flat=|rows:&Vec<Vec<[Option<f64>;CHAIN_FIELDS]>>|rows.iter().flatten().flatten().map(|v|v.map_or(-1e9,|v|v as f32)).collect::<Vec<_>>();
    out.push(("confidence".into(),flat(&proposals)));
    out.push(("re-mask".into(),flat(&holds)));
    let candidates=vec![vec![FieldRef{slot:2,field:2},FieldRef{slot:1,field:RELATION}],
        vec![FieldRef{slot:1,field:RELATION},FieldRef{slot:0,field:4}],vec![FieldRef{slot:0,field:3},FieldRef{slot:2,field:RELATION}]];
    out.push(("dependence".into(),plain.dependence(&pass,&draws[0],&candidates).into_iter().flatten().map(|v|v as f32).collect()));
    (out,draws)
}

/// Alias sets in plain slots, read through their exact leaves, equal the slot programs they took
/// before (`ALIAS_PROGRAMS`) at temperature 1 and at the decoding temperature 0.1, to 1e-5 (byte-law
/// gradients to 1e-5/γ): values, gradients, posteriors, held laws, scores and dependence; the same
/// seeds give the same draws, and every draw stays inside its alias sets.
fn alias_leaves_equal_alias_programs(device:&Device) {
    fn under<T>(old:bool,run:impl FnOnce()->T)->T {
        use crate::chain_partial::ALIAS_PROGRAMS;
        ALIAS_PROGRAMS.with(|flag|flag.set(old));let result=run();ALIAS_PROGRAMS.with(|flag|flag.set(false));result
    }
    for (name,condition,target) in alias_cases() {
        let programs=|old:bool|under(old,||{
            let call=with_bytes(documents(&[3,2,3],3,4,3,device),3);
            call.inputs(&target,&condition).programs.iter().filter(|program|program.is_some()).count()
        });
        let (now,before)=(programs(false),programs(true));
        assert!(now<before,"{name}: alias sets leave the program path ({now} program slots against {before})");
        for temperature in [1.0f32,0.1] {
            let name=format!("{name} at temperature {temperature}");
            let quantities=|old:bool|under(old,||alias_quantities(device,&condition,&target,temperature,64));
            let ((now,now_draws),(before,before_draws))=(quantities(false),quantities(true));
            assert_eq!(now.len(),before.len(),"{name}: the same quantities");
            let mut failures=Vec::new();
            for ((label,actual),(_,expected)) in now.iter().zip(&before) {
                // Byte laws enter divided by γ, so their gradients' f32 rounding grows by 1/γ.
                let tolerance=if label.contains("byte") {1e-5/temperature} else {1e-5};
                assert_eq!(actual.len(),expected.len(),"{name}: {label}");
                for (index,(a,e)) in actual.iter().zip(expected).enumerate() {
                    let relative=(a-e).abs()/e.abs().max(1.0);
                    if a!=e&&!(relative<=tolerance) {failures.push(format!("{label}[{index}]: {a} vs {e} (relative {relative:e}, tolerance {tolerance:e})"));}
                }
            }
            assert!(failures.is_empty(),"{name}: {} differences\n{}",failures.len(),failures.join("\n"));
            assert_eq!(now_draws,before_draws,"{name}: the same seeds draw the same");
            for draw in &now_draws {for (d,document) in draw.documents.iter().enumerate() {for (s,endpoints) in document.endpoints.iter().enumerate() {
                for f in 1..CHAIN_FIELDS {
                    if let FieldEvidence::EndpointValues(points)=&condition[d].fields[s][f] {
                        assert!(points.contains(&endpoints[f-1]),"{name}: draw ({d},{s}) field {f} at {:?} outside its alias set",endpoints[f-1]);
                    }
                }
            }}}
        }
    }
}

#[test]
fn alias_leaves_equal_alias_programs_cpu(){alias_leaves_equal_alias_programs(&device());}

#[test]
fn alias_leaves_equal_alias_programs_gpu(){alias_leaves_equal_alias_programs(&dre_core::gpu_device());}

/// Seconds and tensor operations of single chain primitives at the production circuit size
/// (S = 1024 states, 32 gate groups, 638 relations, token width 300; random toy chains, one
/// byte class), for D rows ∈ {1, 4, 52} and Q slots ∈ {1, 8, 32, 128}: one warm-up, then R
/// repetitions (about 1 s, at least 3) between device synchronizations. One JSON line per cell.
#[test]
#[ignore="CUDA timing; run with DRE_TEST_GPU=1"]
fn single_operation_timings_gpu(){
    use crate::chain_kernels::{backward,Differentiate};
    use dre_core::profile::fusion_counts;
    let device=dre_core::gpu_device();
    let (states,groups,relations,width)=(1024,32,638,300);
    let started=std::time::Instant::now();
    let bench=|name:&str,d:usize,q:usize,largest:usize,run:&mut dyn FnMut()|{
        if started.elapsed().as_secs()>480 {println!("{}",serde_json::json!({"primitive":name,"D":d,"Q":q,"skipped":"time budget"}));return;}
        device.sync().unwrap();
        let warm=std::time::Instant::now();run();device.sync().unwrap();let warm=warm.elapsed().as_secs_f64();
        if warm>20.0 {println!("{}",serde_json::json!({"primitive":name,"D":d,"Q":q,"skipped":"warm-up over 20 s","warmup_seconds":warm}));return;}
        let repetitions=((1.0/warm).ceil() as usize).clamp(3,50);
        let first=fusion_counts();
        let mut times=(0..repetitions).map(|_|{
            device.sync().unwrap();let timer=std::time::Instant::now();run();device.sync().unwrap();timer.elapsed().as_secs_f64()
        }).collect::<Vec<_>>();
        times.sort_by(f64::total_cmp);
        let counts=fusion_counts().since(first);
        println!("{}",serde_json::json!({"primitive":name,"D":d,"Q":q,"median_seconds":times[times.len()/2],"min_seconds":times[0],
            "max_seconds":times[times.len()-1],"repetitions":repetitions,"warmup_seconds":warm,
            "operations":counts.operations as f64/repetitions as f64,"blocks":counts.blocks as f64/repetitions as f64,"largest_elements":largest}));
    };
    for q in [1,8,32,128] {for d in [1,4,52] {
        if started.elapsed().as_secs()>480 {break;}
        let call=Toy::random(7,q,states,groups,relations,width,true).call_repeated(&device,d);
        // Elements of one row's gated partial product `[G,S]` (`chain_gated`).
        let s2=groups*states;
        let condition=vec![ChainEvidence::hidden(q);d];
        // a. one gated transfer of D rows.
        let gates=call.gates.clone().slice([0..d,0..1,0..1]).reshape([d,groups,groups]);
        let x=Tensor::<2>::random([d,states],burn::tensor::Distribution::Uniform(-1.0,0.0),&device);
        let product=crate::chain_gated::GroupedTransition::new(call.log_transition.clone(),groups);
        bench("gated_product",d,q,d*s2,&mut ||{let _=product.product(x.clone(),gates.clone(),false);});
        // b. forward sweep (messages kept) and backward sweep (adjoints only).
        let intrinsic=call.intrinsic();let transfer=call.transfer(&intrinsic);
        let inputs=call.inputs(&condition,&condition);
        bench("forward_sweep",d,q,d*s2,&mut ||{let _=forward(&inputs,&intrinsic,&transfer,true);});
        let kept=forward(&inputs,&intrinsic,&transfer,true);
        bench("backward_sweep",d,q,d*s2,&mut ||{let _=backward(&inputs,&intrinsic,&transfer,&kept,None);});
        bench("backward_sweep_differentiating",d,q,d*s2,&mut ||{let _=backward(&inputs,&intrinsic,&transfer,&kept,Some(Differentiate{posterior:false,flows:false}));});
        // c. one posterior as own_posterior keeps it, read as field marginals.
        bench("posterior",d,q,d*s2,&mut ||{let posterior=call.evidence_posterior(&condition);let _=call.field_marginals(&posterior);});
        // d. replacement partitions (all Q slots), scores and dependence.
        let pass=call.condition_pass(&condition);
        let sample=call.sample(&pass,&ChainUniforms::from_seed(3,call.documents()));
        let per_pass=(GATED_ELEMENTS/(d*s2)).max(1).min(q);
        let slots=[(0..q).collect()];
        bench("replacement_partitions_all_slots",d,q,per_pass*d*s2,&mut ||{
            let _=pass.replacement_partitions(&pass.forward,pass.right(),&[call.inputs(&condition,&condition)],&slots,None);
        });
        let mut held_flags=vec![vec![[false;CHAIN_FIELDS];q];d];
        for document in &mut held_flags {for flags in document.iter_mut() {flags[RELATION]=true;}}
        let shift=|tensor:&Tensor<3>|tensor.clone()*0.7+0.2;
        let held=HeldRows{relation:shift(&call.potentials[RELATION]),endpoints:std::array::from_fn(|f|shift(&call.potentials[f+1])),
            byte_queries:std::array::from_fn(|_|Tensor::zeros([d,q,1],&device)),held:held_flags,byte_sums:None};
        bench("scores",d,q,per_pass*d*s2,&mut ||{let _=call.proposal_log_probabilities(&pass,&sample);let _=call.held_log_probabilities(&pass,&held).unwrap();});
        let candidates=vec![(0..q).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|FieldRef{slot,field})).collect::<Vec<_>>();d];
        bench("dependence",d,q,per_pass*d*s2,&mut ||{let _=call.dependence(&pass,&sample,&candidates);});
        // e. the held-row laws of the relation field, a quarter of each document's slots held.
        let at=vec![(0..q).map(|slot|{let mut flags=[false;CHAIN_FIELDS];flags[RELATION]=slot<q.div_ceil(4);flags}).collect::<Vec<_>>();d];
        let rows=(d*q.div_ceil(4)).next_power_of_two();
        bench("held_row_laws",d,q,rows.min((GATED_ELEMENTS/s2).max(1))*s2,&mut ||{
            let _=call.condition_pass(&condition).left_out_laws(&at,&held,ChainCall::HELD_ROW_ELEMENTS).unwrap();});
        // f. the joint draw with its host read.
        bench("joint_draw",d,q,d*s2,&mut ||{let _=call.sample(&pass,&ChainUniforms::from_seed(3,call.documents()));});
    }}
}

/// The single-operation cells of one size (DRE_OPBENCH_CELL="D,Q", default "4,32"; the production
/// circuit size as in `single_operation_timings_gpu`): forward sweep, backward sweep with and
/// without derivatives, posterior, scores and dependence. Per cell one warm-up, then five timed
/// repetitions between device synchronizations, with tensor operations and fusion blocks per
/// repetition and a digest of the output (its count, sum and sum of squares), so fusion settings
/// can be compared on identical outputs. One JSON line per cell.
#[test]
#[ignore="CUDA timing; run with DRE_TEST_GPU=1"]
fn fusion_setting_cells_gpu(){
    use crate::chain_kernels::{backward,Differentiate};
    use dre_core::profile::fusion_counts;
    let device=dre_core::gpu_device();
    let (states,groups,relations,width)=(1024,32,638,300);
    let cell=std::env::var("DRE_OPBENCH_CELL").unwrap_or_else(|_|"4,32".into());
    let [d,q]=<[usize;2]>::try_from(cell.split(',').map(|x|x.parse().unwrap()).collect::<Vec<_>>()).unwrap();
    let digest=|values:Vec<f64>|serde_json::json!([values.len(),values.iter().sum::<f64>(),values.iter().map(|v|v*v).sum::<f64>()]);
    let read=|tensors:Vec<Tensor<1>>|tensors.into_iter().flat_map(|tensor|tensor.into_data().convert::<f32>().to_vec::<f32>().unwrap())
        .map(f64::from).collect::<Vec<_>>();
    let flat=|tensor:Tensor<2>|{let [rows,width]=tensor.dims();tensor.reshape([rows*width])};
    let flat3=|tensor:Tensor<3>|{let [a,b,c]=tensor.dims();tensor.reshape([a*b*c])};
    let run=|name:&str,f:&mut dyn FnMut()->Vec<f64>|{
        device.sync().unwrap();
        let warm=std::time::Instant::now();let output=f();device.sync().unwrap();let warm=warm.elapsed().as_secs_f64();
        let first=fusion_counts();
        let mut times=(0..5).map(|_|{device.sync().unwrap();let timer=std::time::Instant::now();let _=f();device.sync().unwrap();timer.elapsed().as_secs_f64()})
            .collect::<Vec<_>>();
        times.sort_by(f64::total_cmp);
        let counts=fusion_counts().since(first);
        println!("{}",serde_json::json!({"primitive":name,"D":d,"Q":q,"median_seconds":times[2],"min_seconds":times[0],"max_seconds":times[4],
            "warmup_seconds":warm,"operations":counts.operations as f64/5.0,"blocks":counts.blocks as f64/5.0,"digest":digest(output)}));
    };
    let call=Toy::random(7,q,states,groups,relations,width,true).call_repeated(&device,d);
    let condition=vec![ChainEvidence::hidden(q);d];
    let intrinsic=call.intrinsic();let transfer=call.transfer(&intrinsic);
    let inputs=call.inputs(&condition,&condition);
    run("forward_sweep",&mut ||{let pass=forward(&inputs,&intrinsic,&transfer,true);
        read(vec![pass.log_evidence].into_iter().chain(pass.relation_entry.into_iter().map(|m|flat(m.0))).collect())});
    let kept=forward(&inputs,&intrinsic,&transfer,true);
    run("backward_sweep",&mut ||read(backward(&inputs,&intrinsic,&transfer,&kept,None).empty_beta.into_iter().map(|m|flat(m.0)).collect()));
    run("backward_sweep_differentiating",&mut ||{
        let derivatives=backward(&inputs,&intrinsic,&transfer,&kept,Some(Differentiate{posterior:false,flows:false})).derivatives.unwrap();
        read(derivatives.leaves.into_iter().map(flat3).collect())});
    run("posterior",&mut ||{let posterior=call.evidence_posterior(&condition);let marginals=call.field_marginals(&posterior);
        read(std::iter::once(marginals.relation).chain(marginals.endpoints).map(flat3).collect())});
    let pass=call.condition_pass(&condition);
    let sample=call.sample(&pass,&ChainUniforms::from_seed(3,call.documents()));
    let mut held_flags=vec![vec![[false;CHAIN_FIELDS];q];d];
    for document in &mut held_flags {for flags in document.iter_mut() {flags[RELATION]=true;}}
    let shift=|tensor:&Tensor<3>|tensor.clone()*0.7+0.2;
    let held=HeldRows{relation:shift(&call.potentials[RELATION]),endpoints:std::array::from_fn(|f|shift(&call.potentials[f+1])),
        byte_queries:std::array::from_fn(|_|Tensor::zeros([d,q,1],&device)),held:held_flags,byte_sums:None};
    run("scores",&mut ||{let proposals=call.proposal_log_probabilities(&pass,&sample);
        let holds=call.held_log_probabilities(&pass,&held).unwrap();
        proposals.iter().chain(&holds).flatten().flatten().flatten().copied().collect()});
    let candidates=vec![(0..q).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|FieldRef{slot,field})).collect::<Vec<_>>();d];
    run("dependence",&mut ||call.dependence(&pass,&sample,&candidates).into_iter().flatten().collect());
}
