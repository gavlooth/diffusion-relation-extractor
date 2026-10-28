//! Proposal identity uses source grounding, never a selected bank's ordering.
use burn::prelude::*;
use dre_relations::{SlotPlan,SourcePointerContext};
use dre_relations::pointer::PointerEndpoint;
use sha2::{Digest,Sha256};

pub(crate) fn grounded_pair_key(schema:&str,spans:[usize;4])->u64 {
    let mut digest=Sha256::new();
    digest.update(b"grounded_subject_object_pair_v1");
    digest.update((schema.len() as u64).to_le_bytes());digest.update(schema.as_bytes());
    for offset in spans {digest.update((offset as u64).to_le_bytes());}
    u64::from_le_bytes(digest.finalize()[..8].try_into().expect("SHA256 prefix"))
}

pub(crate) fn observed_pair_key(schema:&str,context:&SourcePointerContext,row:usize,
    observed:&[Option<PointerEndpoint>;4])->u64 {
    let spans=std::array::from_fn(|field|context.raw_offset(row,observed[field]
        .expect("pair proposal identity requires all four supplied endpoints"))
        .expect("pair proposal identity requires legal source offsets"));
    grounded_pair_key(schema,spans)
}

/// Every logical field receives one replayable variate, including inactive fields.
#[allow(clippy::too_many_arguments)]
fn inference_uniforms(plan:&SlotPlan,seed:u64,source_id:&str,source_digest:&[u8;32],
    schema:&str,context:&SourcePointerContext,observed:&[[Option<PointerEndpoint>;4]],
    first_round:usize,end_round:usize,device:&Device,fields:usize,stream:&[u8])->Vec<Tensor<3>> {
    let (batch,queries)=(plan.batch(),plan.slots_per_row());
    assert_eq!(observed.len(),batch*queries);
    let mut source=Sha256::new();
    for part in [stream,source_id.as_bytes(),source_digest.as_slice(),schema.as_bytes()] {
        source.update((part.len() as u64).to_le_bytes());source.update(part);
    }
    source.update(seed.to_le_bytes());source.update([u8::from(plan.is_source_query_plan())]);
    let mut identities=vec![0;batch*queries];
    for (row,slots) in plan.rows().iter().enumerate() {
        let mut document_queries=std::collections::BTreeMap::<usize,usize>::new();
        for (query,slot) in slots.iter().enumerate() {
            let logical=document_queries.entry(slot.document).or_default();
            identities[row*queries+query]=if plan.is_source_query_plan() {*logical as u64}
                else {observed_pair_key(schema,context,row,&observed[row*queries+query])};
            *logical+=1;
        }
    }
    (first_round..end_round).map(|round| {
        let mut uniforms=vec![0.5f32;batch*queries*fields];
        for (row,slots) in plan.rows().iter().enumerate() {for query in 0..slots.len() {for field in 0..fields {
            let mut digest=source.clone();
            for value in [identities[row*queries+query],round as u64,field as u64] {digest.update(value.to_le_bytes());}
            let hash=digest.finalize();let bits=u32::from_le_bytes(hash[..4].try_into().expect("four hash bytes"));
            uniforms[(row*queries+query)*fields+field]=(bits>>8) as f32/16_777_216.0;
        }}}
        Tensor::from_data(TensorData::new(uniforms,[batch,queries,fields]),device)
    }).collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inference_proposal_uniforms(plan:&SlotPlan,seed:u64,source_id:&str,source_digest:&[u8;32],
    schema:&str,context:&SourcePointerContext,observed:&[[Option<PointerEndpoint>;4]],
    first_round:usize,end_round:usize,device:&Device)->Vec<Tensor<3>> {
    inference_uniforms(plan,seed,source_id,source_digest,schema,context,observed,first_round,end_round,device,5,
        b"grounded_inference_joint_proposal_v2")
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn inference_action_uniforms(plan:&SlotPlan,seed:u64,source_id:&str,source_digest:&[u8;32],
    schema:&str,context:&SourcePointerContext,observed:&[[Option<PointerEndpoint>;4]],
    first_round:usize,end_round:usize,device:&Device)->Vec<Tensor<3>> {
    inference_uniforms(plan,seed,source_id,source_digest,schema,context,observed,first_round,end_round,device,2,
        b"grounded_inference_refinement_action_v1")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pair_draws_survive_bank_reorder_and_preserve_schema_roles_and_calls_cpu() {
        use dre_core::{BatchLayout,DocumentLayout};
        use dre_relations::{Candidates,DocumentEntities,Entity,TokenSpan};
        use dre_relations::pointer::SourcePointerDocument;
        let device=Device::ndarray();
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),&device);
        let run=|order:[usize;3],schema:&str| {
            let documents=vec![vec![DocumentEntities {entities:order.iter()
                .map(|&token|Entity::provided(vec![TokenSpan::new(token,token+1)])).collect()}]];
            let plan=SlotPlan::new(&layout.host,&documents,&Candidates::AllOrderedPairs).unwrap().with_slot_padding(8);
            let offsets=[(0,1),(1,2),(2,3)];
            let source=[SourcePointerDocument {row:0,document:0,first_token:0,text:"abc",token_offsets:&offsets}];
            let context=SourcePointerContext::new(&plan,Tensor::zeros([1,3,1],&device),&source,Tensor::zeros([1],&device)).unwrap();
            let mut observed=vec![[None;4];plan.slots_per_row()];
            let mut keys=Vec::new();
            for (query,slot) in plan.rows()[0].iter().enumerate() {
                let subject=order[slot.subject];let object=order[slot.object];
                let [ss,se]=context.span_endpoints(0,0,subject,subject+1)[0];
                let [os,oe]=context.span_endpoints(0,0,object,object+1)[0];
                observed[query]=[Some(ss),Some(se),Some(os),Some(oe)];
                keys.push((subject,object));
            }
            let draws=inference_proposal_uniforms(&plan,17,"document",&[7;32],schema,&context,&observed,0,10,&device);
            let mut mapped=std::collections::BTreeMap::new();
            for (query,key) in keys.into_iter().enumerate() {
                let values=draws.iter().flat_map(|draw|draw.clone().slice([0..1,query..query+1,0..5])
                    .to_data().try_to_vec_as::<f32>().unwrap()).collect::<Vec<_>>();
                mapped.insert(key,values);
            }
            for draw in &draws {
                assert_eq!(draw.clone().slice([0..1,6..8,0..5]).to_data().try_to_vec_as::<f32>().unwrap(),vec![0.5;10]);
            }
            mapped
        };
        let original=run([0,1,2],"redfm");
        assert_eq!(original,run([2,0,1],"redfm"));
        assert_ne!(original[&(0,1)],original[&(1,0)]);
        assert_ne!(original[&(0,1)],run([0,1,2],"sredfm")[&(0,1)]);
        assert_ne!(&original[&(0,1)][..5],&original[&(0,1)][5..10]);
        assert!(original.values().flatten().all(|&value|(0.0..1.0).contains(&value)));
    }
}
