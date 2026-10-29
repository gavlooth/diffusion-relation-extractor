//! Stateless proposal draws and bank-curriculum streams keyed by logical document identity.
use super::*;
use sha2::{Digest,Sha256};

fn mix(mut value:u64)->u64 {
    value=(value^(value>>30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value=(value^(value>>27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value^(value>>31)
}

fn document_key(example:&ProductionExample)->u64 {
    let mut digest=Sha256::new();
    for part in [example.output_schema.as_bytes(),example.record.source.as_bytes(),example.record.id.as_bytes(),example.record.text.as_bytes()] {
        digest.update((part.len() as u64).to_le_bytes());digest.update(part);
    }
    let bytes=digest.finalize();
    u64::from_le_bytes(bytes[..8].try_into().expect("SHA-256 prefix"))
}

fn extend_key(key:u64,value:u64)->u64 {
    mix(key^mix(value.wrapping_add(0x9E37_79B9_7F4A_7C15)))
}
fn example_key(seed:u64,update:usize,occurrence:usize,document:u64)->u64 {
    let key=mix(seed^0xD9E7_4A31_6B02_C85F);
    [update as u64,occurrence as u64,document].into_iter().fold(key,extend_key)
}

fn uniform(key:u64)->f32 {
    // Exactly representable FP32 grid, including zero and excluding one even after conversion.
    ((key>>40) as f32)*(1.0/16_777_216.0)
}

/// One indexed variate per logical query/global round/field, including observed/inactive fields.
/// Packing, padding, independent evidence RNGs and physical retry order never enter the key.
#[allow(clippy::too_many_arguments)]
fn indexed_uniforms(examples:&[ProductionExample],documents:&[PackedDocument],plan:&SlotPlan,
    provided:Option<bool>,seed:u64,update:usize,occurrence_offset:usize,first_round:usize,end_round:usize,
    identity:Option<(&SourcePointerContext,&[[Option<dre_relations::pointer::PointerEndpoint>;4]])>,
    device:&Device,fields:usize,stream:u64)->Vec<Tensor<3>> {
    assert!(first_round<end_round);
    let (batch,slots)=(plan.batch(),plan.slots_per_row());
    let mut values=vec![vec![0.5;batch*slots*fields];end_round-first_round];
    for document in documents.iter().filter(|document|provided.is_none_or(|value|document.provided==value)) {
        let key=stream_seed(seed,update,occurrence_offset+document.example,&examples[document.example],stream);
        for (local,query) in document.queries.clone().enumerate() {
            let logical=if plan.is_source_query_plan() {local as u64} else {
                let (context,observed)=identity.expect("pair proposal draws require source-grounded identity");
                crate::proposal_identity::observed_pair_key(&examples[document.example].output_schema,context,
                    document.row,&observed[document.row*slots+query])
            };
            let query_key=extend_key(key,logical);
            for round in first_round..end_round {
                let round_key=extend_key(query_key,round as u64);
                for field in 0..fields {
                    values[round-first_round][(document.row*slots+query)*fields+field]=uniform(extend_key(round_key,field as u64));
                }
            }
        }
    }
    values.into_iter().map(|values|Tensor::from_data(TensorData::new(values,[batch,slots,fields]),device)).collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn proposal_uniforms(examples:&[ProductionExample],documents:&[PackedDocument],plan:&SlotPlan,
    provided:Option<bool>,seed:u64,update:usize,occurrence_offset:usize,first_round:usize,end_round:usize,
    identity:Option<(&SourcePointerContext,&[[Option<dre_relations::pointer::PointerEndpoint>;4]])>,
    device:&Device)->Vec<Tensor<3>> {
    indexed_uniforms(examples,documents,plan,provided,seed,update,occurrence_offset,first_round,end_round,identity,device,5,8)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn action_uniforms(examples:&[ProductionExample],documents:&[PackedDocument],plan:&SlotPlan,
    provided:Option<bool>,seed:u64,update:usize,occurrence_offset:usize,first_round:usize,end_round:usize,
    identity:Option<(&SourcePointerContext,&[[Option<dre_relations::pointer::PointerEndpoint>;4]])>,
    device:&Device)->Vec<Tensor<3>> {
    indexed_uniforms(examples,documents,plan,provided,seed,update,occurrence_offset,first_round,end_round,identity,device,2,9)
}

/// State-circuit evidence levels of gold-centered fields: one variate per logical
/// query/global call/field (stream 10).
#[allow(clippy::too_many_arguments)]
pub(super) fn state_evidence_uniforms(examples:&[ProductionExample],documents:&[PackedDocument],plan:&SlotPlan,
    provided:Option<bool>,seed:u64,update:usize,occurrence_offset:usize,first_round:usize,end_round:usize,
    identity:Option<(&SourcePointerContext,&[[Option<dre_relations::pointer::PointerEndpoint>;4]])>,
    device:&Device)->Vec<Tensor<3>> {
    indexed_uniforms(examples,documents,plan,provided,seed,update,occurrence_offset,first_round,end_round,identity,device,5,10)
}

/// 1:1 gold/sample state centering per logical document, alternating on consecutive updates.
/// Keyed apart from the bank mix so the two mixes are not confounded.
pub(super) fn state_gold_episode(example:&ProductionExample,update:usize,seed:u64)->bool {
    (mix(document_key(example)^mix(seed^0x5354_4154_4547_4F4C))^update as u64)&1==0
}

pub(super) fn stream_seed(seed:u64,update:usize,occurrence:usize,example:&ProductionExample,stream:u64)->u64 {
    extend_key(example_key(seed,update,occurrence,document_key(example)),stream)
}


#[cfg(test)]
mod tests {
    use super::*;
    fn host(tensor:&Tensor<3>)->Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}

    #[test]
    fn proposal_uniforms_replay_across_packing_padding_and_occurrence_slices_cpu() {
        let (example,_)=super::super::exp004_tests::example();
        let examples=vec![example.clone(),example];let length=examples[0].tokenized.len();let device=Device::ndarray();
        let packed=SlotPlan::queries(&DocumentLayout::packed(vec![vec![length,length]],length*2),&[vec![3,2]]).unwrap();
        let packed_docs=[
            PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..3,provided:false},
            PackedDocument {example:1,row:0,document:1,first_token:length,queries:3..5,provided:false}];
        let draws=proposal_uniforms(&examples,&packed_docs,&packed,None,4,18,0,0,10,None,&device);
        let actions=action_uniforms(&examples,&packed_docs,&packed,None,4,18,0,0,10,None,&device);
        let unpacked=SlotPlan::queries(&DocumentLayout::packed(vec![vec![length],vec![length],Vec::new()],length*2),
            &[vec![2],vec![3],Vec::new()]).unwrap().with_slot_padding(16);
        let unpacked_docs=[
            PackedDocument {example:1,row:0,document:0,first_token:0,queries:0..2,provided:false},
            PackedDocument {example:0,row:1,document:0,first_token:0,queries:0..3,provided:false}];
        device.seed(999);let mut evidence=StdRng::seed_from_u64(123);
        for _ in 0..83 {let _:u64=rand::Rng::random(&mut evidence);}
        let replay=proposal_uniforms(&examples,&unpacked_docs,&unpacked,None,4,18,0,0,10,None,&device);
        let replay_actions=action_uniforms(&examples,&unpacked_docs,&unpacked,None,4,18,0,0,10,None,&device);
        for round in 0..10 {for (packed_queries,row,queries) in [(0..3,1,0..3),(3..5,0,0..2)] {
            assert_eq!(host(&draws[round].clone().slice([0..1,packed_queries.clone(),0..5])),
                host(&replay[round].clone().slice([row..row+1,queries.clone(),0..5])));
            assert_eq!(host(&actions[round].clone().slice([0..1,packed_queries.clone(),0..2])),
                host(&replay_actions[round].clone().slice([row..row+1,queries.clone(),0..2])));
        }}
        let single=SlotPlan::queries(&DocumentLayout::packed(vec![vec![length]],length),&[vec![2]]).unwrap();
        let single_doc=[PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}];
        let sliced=proposal_uniforms(&examples[1..],&single_doc,&single,None,4,18,1,3,10,None,&device);
        for round in 3..10 {assert_eq!(host(&draws[round].clone().slice([0..1,3..5,0..5])),host(&sliced[round-3]));}
        assert!(draws.iter().flat_map(host).all(|value|(0.0..1.0).contains(&value)));
        assert_ne!(host(&draws[0]),host(&draws[1]));
        assert_ne!(host(&draws[0].clone().slice([0..1,0..2,0..5])),host(&draws[0].clone().slice([0..1,3..5,0..5])));
        assert_ne!(host(&actions[0]),host(&draws[0].clone().slice([0..1,0..5,0..2])));
        let levels=state_evidence_uniforms(&examples,&packed_docs,&packed,None,4,18,0,0,10,None,&device);
        let replay_levels=state_evidence_uniforms(&examples,&unpacked_docs,&unpacked,None,4,18,0,0,10,None,&device);
        for round in 0..10 {for (packed_queries,row,queries) in [(0..3,1,0..3),(3..5,0,0..2)] {
            assert_eq!(host(&levels[round].clone().slice([0..1,packed_queries.clone(),0..5])),
                host(&replay_levels[round].clone().slice([row..row+1,queries.clone(),0..5])));
        }}
        assert_ne!(host(&levels[0]),host(&draws[0]),"state levels are a separate stream");
        let example=&examples[0];
        assert_eq!(state_gold_episode(example,5,4),state_gold_episode(&example.clone(),5,4));
        assert_ne!(state_gold_episode(example,5,4),state_gold_episode(example,6,4),"modes alternate across updates");
    }
}
