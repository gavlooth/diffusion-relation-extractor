//! H050 count score (docs/true_soft_diffusion_design.md §23): the count node's unconstrained
//! marginal at a document's true count, −log P(C = L | s), for an exhaustively annotated
//! document. The clean target is the canonical gold prefix (training's gold order, first source
//! alternative); the states are the all-hidden state and one keyed direct corruption of that
//! target at every nonterminal time 1..K−1. Corruptions are keyed by the document and time only,
//! so every checkpoint scores the same states. The scored posterior is not conditioned on the
//! observed count or on the gold prefix. Nothing here changes extraction.
use super::*;
use dre_relations::count_field::{CountLaw,CountRandom};
use dre_relations::count_node::CountEvent;
use dre_relations::field_state::{FieldAssignment,FieldState};
use crate::counted::{COUNT_CORRUPTION_PURPOSE,SlotSets,count_inputs};
use crate::train::production_loop::gold_likelihood::canonical_gold_prefix;

/// Purpose of the keyed slot corruption noise (training's direct corruption uses the same).
const SLOT_CORRUPTION_PURPOSE:usize=44;

/// One document's count scores (natural logarithms).
#[derive(Debug,Clone,Serialize)]
pub struct DocumentCountScore {
    /// True count L: distinct positive gold facts.
    pub count:usize,
    /// Layout capacity Q, the support of the count field.
    pub capacity:usize,
    pub tokens:usize,
    /// −log P(C = L | all-hidden state).
    pub hidden_nll:f64,
    /// −log π0(L): the feature-free conversion law (H047 Re-DocRED fit) truncated to 0..=Q.
    pub start_law_nll:f64,
    /// −log P(C = L | s_j) for j = 1..K−1, in time order.
    pub corrupted_nll:Vec<f64>,
    /// Materialised slots M(c_j) of each corrupted state.
    pub materialised:Vec<usize>,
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
        let document_keys=vec![vec![document_key]];
        let seed=self.config.train.sampling_seed;
        let features=pooled_document_features(&encoded.h_final,&[vec![(0,t)]]).map_err(ExtractError::Output)?.remove(0);
        let hidden=DocumentCount::hidden(capacity,features,t,document_key).map_err(ExtractError::Output)?;
        let set_source=SetSource{layout:&layout.host,source:&source_context,allowed:vec![(0,0,ontology.allowed.clone())],
            labels:ontology.labels.len(),no_relation:ontology.no_relation,device:self.device.clone()};
        let event=CountEvent{min:count,max:count,prefix:Vec::new()};
        let mut score=|counts:&[Vec<DocumentCount>],sets:&SlotSets,state:&FieldState|->Result<f64,ExtractError>{
            cache.reset_slot_metadata();
            let frame=self.model.denoiser.step(&sets.plan,&sets.slots,&cache,&sets.context,relations,&sets.domains,state,&sets.reference,None)
                .map_err(ExtractError::Output)?;
            let inputs=count_inputs(&frame,sets,counts,&self.count_network).map_err(ExtractError::Output)?;
            let nll=-inputs[0][0].event_log_probability(&event);
            if nll.is_nan(){return Err(ExtractError::Output(format!("count score is not a number in {}",example.record.id)));}
            Ok(nll)
        };
        let counts=vec![vec![hidden.clone()]];
        let sets=set_source.sets(vec![vec![SetSize::of(&hidden.state)]]).map_err(ExtractError::Output)?;
        let hidden_nll=score(&counts,&sets,&sets.hidden_state(&set_source).map_err(ExtractError::Output)?)?;
        let empty=FieldAssignment{relation:ontology.no_relation,endpoints:[dre_relations::PointerEndpoint{token:0,byte_offset:0};4]};
        let (mut corrupted_nll,mut materialised)=(Vec::with_capacity(TRIPLET_STEPS-1),Vec::with_capacity(TRIPLET_STEPS-1));
        for time in 1..TRIPLET_STEPS {
            let mut document=hidden.clone();
            document.state=hidden.state.corrupt(count,time,&mut CountRandom::new(document_key,seed,COUNT_CORRUPTION_PURPOSE,time))
                .map_err(ExtractError::Output)?;
            let size=SetSize::of(&document.state);
            let sets=set_source.sets(vec![vec![size]]).map_err(ExtractError::Output)?;
            let mut assignments=vec![None;sets.owners()];let mut times=vec![TRIPLET_STEPS;sets.owners()];
            for slot in 0..size.materialised {
                let owner=sets.owner(0,0,slot).ok_or_else(||ExtractError::Output("materialised slot outside its set".into()))?;
                assignments[owner]=Some(clean.get(slot).cloned().unwrap_or_else(||empty.clone()));times[owner]=time;
            }
            let state=FieldState::corrupt(&sets.plan,&sets.domains,&sets.reference,ontology.labels.len(),ontology.no_relation,
                &assignments,&times,&document_keys,seed,SLOT_CORRUPTION_PURPOSE).map_err(ExtractError::Output)?;
            corrupted_nll.push(score(&[vec![document]],&sets,&state)?);materialised.push(size.materialised);
        }
        Ok(DocumentCountScore{count,capacity,tokens:t,hidden_nll,start_law_nll:-CountLaw::prior(capacity,t).log(count),
            corrupted_nll,materialised})
    }
}
