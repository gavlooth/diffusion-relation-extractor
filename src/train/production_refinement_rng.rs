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
    for part in [example.record.source.as_bytes(),example.record.id.as_bytes(),example.record.text.as_bytes()] {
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
pub(super) fn proposal_uniforms(examples:&[ProductionExample],documents:&[PackedDocument],plan:&SlotPlan,
    provided:Option<bool>,seed:u64,update:usize,occurrence_offset:usize,first_round:usize,end_round:usize,
    device:&Device)->Vec<Tensor<3>> {
    assert!(first_round<end_round);
    let [batch,slots,fields]=[plan.batch(),plan.slots_per_row(),5];
    let mut values=vec![vec![0.5;batch*slots*fields];end_round-first_round];
    for document in documents.iter().filter(|document|provided.is_none_or(|value|document.provided==value)) {
        let key=stream_seed(seed,update,occurrence_offset+document.example,&examples[document.example],8);
        for (local,query) in document.queries.clone().enumerate() {
            let query_key=extend_key(key,local as u64);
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

pub(super) fn stream_seed(seed:u64,update:usize,occurrence:usize,example:&ProductionExample,stream:u64)->u64 {
    extend_key(example_key(seed,update,occurrence,document_key(example)),stream)
}

/// The source-token clock changes only after a successful optimizer update.
pub(super) fn gold_bank(example:&ProductionExample,seed:u64,update:usize,occurrence:usize,continuation_tokens:u64)->bool {
    let key=stream_seed(seed,update,occurrence,example,3);
    ((key>>11) as f64)*(1.0/9_007_199_254_740_992.0)<if continuation_tokens<1_000_000 {0.5}else{0.25}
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
        let draws=proposal_uniforms(&examples,&packed_docs,&packed,None,4,18,0,0,10,&device);
        let unpacked=SlotPlan::queries(&DocumentLayout::packed(vec![vec![length],vec![length],Vec::new()],length*2),
            &[vec![2],vec![3],Vec::new()]).unwrap().with_slot_padding(16);
        let unpacked_docs=[
            PackedDocument {example:1,row:0,document:0,first_token:0,queries:0..2,provided:false},
            PackedDocument {example:0,row:1,document:0,first_token:0,queries:0..3,provided:false}];
        device.seed(999);let mut evidence=StdRng::seed_from_u64(123);
        for _ in 0..83 {let _:u64=rand::Rng::random(&mut evidence);}
        let replay=proposal_uniforms(&examples,&unpacked_docs,&unpacked,None,4,18,0,0,10,&device);
        for round in 0..10 {for (packed_queries,row,queries) in [(0..3,1,0..3),(3..5,0,0..2)] {
            assert_eq!(host(&draws[round].clone().slice([0..1,packed_queries,0..5])),
                host(&replay[round].clone().slice([row..row+1,queries,0..5])));
        }}
        let single=SlotPlan::queries(&DocumentLayout::packed(vec![vec![length]],length),&[vec![2]]).unwrap();
        let single_doc=[PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}];
        let sliced=proposal_uniforms(&examples[1..],&single_doc,&single,None,4,18,1,3,10,&device);
        for round in 3..10 {assert_eq!(host(&draws[round].clone().slice([0..1,3..5,0..5])),host(&sliced[round-3]));}
        assert!(draws.iter().flat_map(host).all(|value|(0.0..1.0).contains(&value)));
        assert_ne!(host(&draws[0]),host(&draws[1]));
        assert_ne!(host(&draws[0].clone().slice([0..1,0..2,0..5])),host(&draws[0].clone().slice([0..1,3..5,0..5])));
    }
}
