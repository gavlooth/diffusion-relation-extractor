//! H050 count score: the count node's unconstrained marginal at a document's true count,
//! −log P(C = L | s), for an exhaustively annotated document. The clean target is the canonical
//! gold prefix (training's gold order, first source alternative; slots at or above L are EMPTY);
//! the states are the all-hidden state and one keyed masked corruption of that target at every
//! nonterminal time j = 1..K−1 (docs/soft_masked_diffusion_design.md §B3: each field hidden iff its
//! reveal time u ≤ j, no soft mask). Corruptions are keyed by the document and time only, so every
//! checkpoint scores the same states. The scored law is conditioned on the revealed fields of the
//! state (their count limits included), never on the observed count. Nothing here changes extraction.
use super::*;
use dre_relations::count_field::{COUNT_PRIOR_FIT,CountLaw};
use dre_relations::count_node::CountEvent;
use dre_relations::field_state::FieldAssignment;
use dre_relations::triplet::indexed_uniform;
use crate::counted::{SlotSets,count_inputs};
use crate::train::production_loop::gold_likelihood::canonical_gold_prefix;

/// Channel of the keyed reveal times of the masked corruption.
const REVEAL_TIME_CHANNEL:usize=44;

/// One document's count scores (natural logarithms).
#[derive(Debug,Clone,Serialize)]
pub struct DocumentCountScore {
    /// True count L: distinct positive gold facts.
    pub count:usize,
    /// Layout capacity Q, the support of the count node.
    pub capacity:usize,
    pub tokens:usize,
    /// −log P(C = L | all-hidden state).
    pub hidden_nll:f64,
    /// −log π0(L): the feature-free conversion law (H047 Re-DocRED fit) truncated to 0..=Q.
    pub start_law_nll:f64,
    /// −log P(C = L | s_j) for j = 1..K−1, in time order.
    pub corrupted_nll:Vec<f64>,
    /// Slots with a denoiser row in each corrupted state.
    pub rows:Vec<usize>,
}

/// Whether field `field` of logical slot `slot` is revealed at time j: its keyed reveal time
/// u ∈ {1..K} exceeds j (P = 1 − j/K, design §B3).
fn revealed_at(seed:u64,key:u64,slot:usize,field:usize,time:usize)->bool {
    let reveal=(f64::from(indexed_uniform(seed,key,0,slot,field,REVEAL_TIME_CHANNEL))*TRIPLET_STEPS as f64) as usize+1;
    reveal>time
}

impl Extractor {
    pub(crate) fn count_score(&self,example:&ProductionExample,relations:&Tensor<2>)->Result<DocumentCountScore,ExtractError>{
        let ontology=PreparedExtractionOntology::native(&self.config,&example.output_schema)?;
        let raw=example.record.text.as_bytes();
        let source=SourceText::from_bytes(raw).map_err(|e|ExtractError::InvalidUtf8{valid_up_to:e.valid_up_to})?;
        let tokenized=TokenizedSource::new(&self.tokenizer,source.clone()).map_err(|e|ExtractError::Tokenizer(format!("{e:?}")))?;
        if tokenized.is_empty(){return Err(ExtractError::EmptySource);}
        let t=tokenized.len();if t>self.config.encoder.max_tokens{return Err(ExtractError::TooLong{tokens:t,max_tokens:self.config.encoder.max_tokens});}
        let input_ids=Tensor::<2,Int>::from_data(TensorData::new(tokenized.ids().iter().map(|&id|id as i32).collect::<Vec<_>>(),[1,t]),&self.device);
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[t],t),&self.device);
        let encoded=self.model.encode(&input_ids,&layout);
        let prior=self.model.prepare_source_prior(encoded.h_final.clone(),&layout);
        let capacity=TripletDenoiserConfig::query_count(t);
        let source_plan=SlotPlan::queries(&layout.host,&[vec![1]]).map_err(|e|ExtractError::Output(e.to_string()))?;
        let offsets:Vec<_>=tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
        let docs=[dre_relations::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:source.as_str(),token_offsets:&offsets}];
        let source_context=SourcePointerContext::new(&source_plan,encoded.h_final.clone(),&docs,self.model.denoiser.pointer_head.none.val()).map_err(ExtractError::Output)?;
        let clean=canonical_gold_prefix(&self.config,example,&source_context,capacity).map_err(ExtractError::Output)?;
        let count=clean.len();
        let mut cache=self.model.denoiser.prepare(encoded.h_early,encoded.h_final.clone(),&layout);
        cache.token_priors=Some(self.model.source_token_priors(&prior,&layout));
        cache.span_prior=Some((self.model.mention_head.clone(),prior.cache));
        let mut identity=example.record.id.as_bytes().to_vec();identity.extend_from_slice(&sha256(raw));identity.extend_from_slice(ontology.identity.as_bytes());
        let identity=sha256(&identity);let document_key=u64::from_le_bytes(identity[..8].try_into().expect("eight hash bytes"));
        let seed=self.config.train.sampling_seed;
        let features=pooled_document_features(&encoded.h_final,&[vec![(0,t)]]).map_err(ExtractError::Output)?.remove(0);
        let counts=vec![vec![DocumentCount::new(capacity,features,t,document_key)]];
        let set_source=SetSource{layout:&layout.host,source:&source_context,allowed:vec![(0,0,ontology.allowed.clone())],
            labels:ontology.labels.len(),no_relation:ontology.no_relation,device:self.device.clone()};
        let event=CountEvent{min:count,max:count,prefix:Vec::new()};
        let mut score=|sets:&SlotSets,state:&MaskedState|->Result<f64,ExtractError>{
            cache.reset_slot_metadata();
            let frame=self.model.denoiser.step(&sets.plan,&sets.slots,&cache,&sets.context,relations,&sets.domains,state,&sets.reference,None)
                .map_err(ExtractError::Output)?;
            let inputs=count_inputs(&frame,sets,state,&counts,&self.count_network).map_err(ExtractError::Output)?;
            let nll=-inputs[0][0].event_log_probability(&event);
            if nll.is_nan(){return Err(ExtractError::Output(format!("count score is not a number in {}",example.record.id)));}
            Ok(nll)
        };
        let sets=set_source.sets(vec![vec![SetSize{size:1,rows:0}]]).map_err(ExtractError::Output)?;
        let hidden_nll=score(&sets,&sets.hidden_state(&set_source).map_err(ExtractError::Output)?)?;
        let empty=FieldAssignment{relation:ontology.no_relation,endpoints:[dre_relations::PointerEndpoint{token:0,byte_offset:0};4]};
        let (mut corrupted_nll,mut rows)=(Vec::with_capacity(TRIPLET_STEPS-1),Vec::with_capacity(TRIPLET_STEPS-1));
        for time in 1..TRIPLET_STEPS {
            // Slots at or above L are EMPTY; only the first of them with a revealed field matters
            // (it is the count's upper limit and implies every slot above it, design §B3).
            let first_empty=(count..capacity).find(|&slot|(0..5).any(|field|revealed_at(seed,document_key,slot,field,time)));
            let size=first_empty.map_or(count,|slot|slot+1).max(1);
            let sets=set_source.sets(vec![vec![SetSize{size,rows:0}]]).map_err(ExtractError::Output)?;
            let mut assignments=vec![None;sets.owners()];let mut reveal=vec![[false;5];sets.owners()];
            for slot in 0..size {
                let owner=sets.owner(0,0,slot).ok_or_else(||ExtractError::Output("corrupted slot outside its set".into()))?;
                if slot>=count&&Some(slot)!=first_empty {continue;}
                assignments[owner]=Some(clean.get(slot).cloned().unwrap_or_else(||empty.clone()));
                reveal[owner]=std::array::from_fn(|field|revealed_at(seed,document_key,slot,field,time));
            }
            let state=MaskedState::revealed(&sets.plan,&sets.domains,&sets.reference,ontology.labels.len(),ontology.no_relation,&assignments,&reveal)
                .map_err(ExtractError::Output)?;
            let pool=GpuCandidatePool::new(&sets.plan,ontology.no_relation,&self.device);
            let (sets,state,_)=sets.on_state_rows(&set_source,&state,&pool).map_err(ExtractError::Output)?;
            corrupted_nll.push(score(&sets,&state)?);rows.push(sets.sizes[0][0].rows);
        }
        let [a,b,log_alpha]=COUNT_PRIOR_FIT;
        let start=CountLaw::negative_binomial(capacity,(a+b*(t as f64).ln()).exp(),log_alpha.exp());
        Ok(DocumentCountScore{count,capacity,tokens:t,hidden_nll,start_law_nll:-start.log(count),corrupted_nll,rows})
    }
}
