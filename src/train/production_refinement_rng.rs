//! Independent per-action exploration: no device, evidence-sampling or physical-packing RNG state.
use super::*;
use sha2::{Digest,Sha256};
use dre_relations::remask::{REFINEMENT_ROUNDS,REMASK_FIELDS};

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
#[cfg(test)]
fn action_key(seed:u64,update:usize,occurrence:usize,document:u64,slot:usize,round:usize,field:usize)->u64 {
    [slot as u64,round as u64,field as u64].into_iter().fold(example_key(seed,update,occurrence,document),extend_key)
}

fn flip(key:u64,probability:f64)->bool {
    // The high 53 bits produce an exact uniform grid in [0,1), independently for every action key.
    ((key>>11) as f64)*(1.0/9_007_199_254_740_992.0)<probability
}

pub(super) fn exploration_flips(config:&RelationExtractorConfig,examples:&[ProductionExample],documents:&[PackedDocument],
    plan:&SlotPlan,provided:bool,update:usize,occurrence_offset:usize,device:&Device)->Tensor<4> {
    let [rounds,batch,slots,fields]=[REFINEMENT_ROUNDS-1,plan.batch(),plan.slots_per_row(),REMASK_FIELDS];
    let probability=config.train.refinement_exploration_probability;
    if probability==0.0 {return Tensor::zeros([rounds,batch,slots,fields],device);}
    let mut flips=vec![0.0;rounds*batch*slots*fields];
    for document in documents.iter().filter(|document|document.provided==provided&&!document.queries.is_empty()) {
        let key=example_key(config.train.refinement_exploration_seed,update,occurrence_offset+document.example,
            document_key(&examples[document.example]));
        for (local_slot,query) in document.queries.clone().enumerate() {
            let slot_key=extend_key(key,local_slot as u64);
            for round in 0..rounds {
                let round_key=extend_key(slot_key,round as u64);
                for field in 0..fields {
                    flips[((round*batch+document.row)*slots+query)*fields+field]=
                        f32::from(flip(extend_key(round_key,field as u64),probability));
                }
            }
        }
    }
    Tensor::from_data(TensorData::new(flips,[rounds,batch,slots,fields]),device)
}

/// Stateless A5 streams use logical document occurrences and global rounds, never physical rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn window_flips(config:&RelationExtractorConfig,examples:&[ProductionExample],documents:&[PackedDocument],
    plan:&SlotPlan,update:usize,occurrence_offset:usize,first_round:usize,end_round:usize,device:&Device)->Tensor<4> {
    assert!(first_round<end_round&&end_round<=config.denoiser.refinement_steps);
    let [rounds,batch,slots,fields]=[end_round-first_round-1,plan.batch(),plan.slots_per_row(),REMASK_FIELDS];
    let mut values=vec![0.0;rounds*batch*slots*fields];
    for document in documents.iter().filter(|document|!document.queries.is_empty()) {
        let key=stream_seed(config.train.refinement_exploration_seed,update,occurrence_offset+document.example,
            &examples[document.example],if first_round==0 {1}else{2});
        for (local,query) in document.queries.clone().enumerate() {
            for round in 0..rounds {for field in 0..fields {
                let action=[local as u64,(first_round+round) as u64,field as u64].into_iter().fold(key,extend_key);
                values[((round*batch+document.row)*slots+query)*fields+field]=
                    f32::from(flip(action,config.train.refinement_exploration_probability));
            }}
        }
    }
    Tensor::from_data(TensorData::new(values,[rounds,batch,slots,fields]),device)
}

pub(super) fn stream_seed(seed:u64,update:usize,occurrence:usize,example:&ProductionExample,stream:u64)->u64 {
    extend_key(example_key(seed,update,occurrence,document_key(example)),stream)
}

/// The committed source-token clock changes only after a successful optimizer update.
pub(super) fn gold_bank(example:&ProductionExample,seed:u64,update:usize,occurrence:usize,continuation_tokens:u64)->bool {
    flip(stream_seed(seed,update,occurrence,example,3),if continuation_tokens<1_000_000 {0.5}else{0.25})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp004_exploration_masks_survive_repacking_padding_and_sliced_occurrences_cpu() {
        let (example,mut config)=super::super::exp004_tests::example();
        config.train.refinement_exploration_probability=0.5;
        let examples=vec![example.clone(),example];let length=examples[0].tokenized.len();let device=Device::ndarray();
        let packed=SlotPlan::queries(&DocumentLayout::packed(vec![vec![length,length]],length*2),&[vec![3,2]]).unwrap();
        let packed_docs=[
            PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..3,provided:false},
            PackedDocument {example:1,row:0,document:1,first_token:length,queries:3..5,provided:false}];
        let packed_flips=exploration_flips(&config,&examples,&packed_docs,&packed,false,18,0,&device);
        let unpacked=SlotPlan::queries(&DocumentLayout::packed(vec![vec![length],vec![length],Vec::new()],length*2),
            &[vec![2],vec![3],Vec::new()]).unwrap().with_slot_padding(16);
        let unpacked_docs=[
            PackedDocument {example:1,row:0,document:0,first_token:0,queries:0..2,provided:false},
            PackedDocument {example:0,row:1,document:0,first_token:0,queries:0..3,provided:false}];
        device.seed(999);let mut evidence=StdRng::seed_from_u64(123);
        for _ in 0..83 {let _:u64=rand::Rng::random(&mut evidence);}
        let unpacked_flips=exploration_flips(&config,&examples,&unpacked_docs,&unpacked,false,18,0,&device);
        for (packed_queries,row,queries) in [(0..3,1,0..3),(3..5,0,0..2)] {
            assert_eq!(host(packed_flips.clone().slice([0..7,0..1,packed_queries,0..6])),
                host(unpacked_flips.clone().slice([0..7,row..row+1,queries,0..6])));
        }
        assert!(host(unpacked_flips.slice([0..7,2..3,0..16,0..6])).iter().all(|&value|value==0.0));
        let single=SlotPlan::queries(&DocumentLayout::packed(vec![vec![length]],length),&[vec![2]]).unwrap();
        let single_doc=[PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}];
        assert_eq!(host(packed_flips.slice([0..7,0..1,3..5,0..6])),
            host(exploration_flips(&config,&examples[1..],&single_doc,&single,false,18,1,&device)));
        config.train.refinement_exploration_probability=0.0;
        assert!(host(exploration_flips(&config,&examples[1..],&single_doc,&single,false,18,1,&device)).iter().all(|&value|value==0.0));
    }

    #[test]
    fn exp004_exploration_keys_replay_without_packing_or_other_rng_state_cpu() {
        let keys=(0..7).flat_map(|round|(0..6).map(move |field|action_key(4,38,9,123,2,round,field))).collect::<Vec<_>>();
        let mut evidence=StdRng::seed_from_u64(61);
        for _ in 0..127 {let _:u64=rand::Rng::random(&mut evidence);}
        let replay=(0..7).flat_map(|round|(0..6).map(move |field|action_key(4,38,9,123,2,round,field))).collect::<Vec<_>>();
        assert_eq!(keys,replay);
        assert_eq!(keys.iter().copied().collect::<BTreeSet<_>>().len(),42,"each field/round gets its own draw");
        assert_ne!(keys[0],action_key(4,38,10,123,2,0,0),"repeated documents have distinct occurrence keys");
        assert_ne!(keys[0],action_key(4,39,9,123,2,0,0));
        assert!(keys.iter().all(|&key|!flip(key,0.0)));
    }

    #[test]
    fn exp004_exploration_fields_can_flip_independently_cpu() {
        let mut saw_multiple=false;let mut saw_none=false;
        for occurrence in 0..512 {
            let count=(0..6).filter(|&field|flip(action_key(4,5,occurrence,77,0,0,field),0.5)).count();
            saw_multiple|=count>1;saw_none|=count==0;
        }
        assert!(saw_multiple&&saw_none,"exploration is not coupled to one flip per query");
    }
}
