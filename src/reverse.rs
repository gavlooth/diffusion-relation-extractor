//! One reverse call of the extraction (plan §A4): S2 Algorithm 3 on the document chain with the
//! owner's learned re-masking, per trajectory and per document.
//!
//! State: supplied fields (never candidates), revealed predicted fields with their values, and
//! hidden fields. A revealed ∅ is the relation EMPTY at slot e and says the chain stopped at a
//! boundary ≤ e: every field of the slots after e, and every hidden field of slot e, is implied ∅
//! and takes part in nothing until that ∅ is re-masked (absorbing END, plan §A4 step 8).
//!
//! Ending the list is one variable, the relation's EMPTY, as training shows it (production_triplet
//! reveals END as the relation EMPTY at slot L and never a ⊥ endpoint). A slot's ⊥ endpoints follow
//! from its relation: an endpoint stays a candidate for its positive value, and when the draw puts
//! the slot past the stop, its commit is the relation EMPTY at that slot (the same event, count ≤
//! slot, so the condition and the reverse law are unchanged). The candidate set still depends on
//! the revealed state only.
//!
//! Blocks (S2 Algorithm 3 "Dependence-adaptive decoding of one block", Table 4 block length 32,
//! A.3.2 "block length 32, response-anchored block grids, and EOS-based early stopping"): the chain
//! positions slot·5 + field are cut into blocks of `BLOCK_POSITIONS` = 32 from position 0, so a
//! block is 6.4 slots and its edges fall inside slots (a 256-slot document is 40 blocks). The
//! active block is the block of the first hidden field in chain order; it has at most M calls
//! (Algorithm 3's step cap, the setting `block_steps`), counted per block. Earlier blocks are
//! fixed revealed context (Algorithm 3 decodes "one block" given the sequence before it; A.3.2:
//! "block causal attention is trained with completed preceding blocks"): their fields are never
//! re-masked and a completed block never reopens. Later blocks are hidden and only marginalised.
//! A revealed ∅ implies every later field, so once the active block holds no hidden field the
//! next block opens only if no revealed ∅ has ended the list, and the fields after the end are
//! never candidates. Every block therefore has at most M calls and a document at most M per block.
//!
//! The canvas (H054): a document starts with the chain positions of one block (`CanvasEnd::canvas`
//! of one block, open past its edge unless that is the cap). When the active block lies past an
//! open edge, or no field of the canvas is hidden and no revealed ∅ has ended the list, the canvas
//! grows by one block before the next call (`grows`, `grow`). The revealed values stay; the next
//! call's circuit is rebuilt on the wider canvas and conditions on them (the caller rebuilds the
//! network state with the plain mask, as at call 1). At the cap the stop is forced and the canvas
//! never grows.
//!
//! A call k = 1..M of the active block, from this call's circuit C_k (`CallLaw`):
//! 1. x̂ ∼ C_k(hidden | revealed), one exact joint draw over the whole chain (stop included);
//! 2. the block's last call (k ≥ M): every hidden field of the block takes its value in x̂
//!    (Algorithm 3 lines 8–9, "complete the block");
//! 3. scores of the block's hidden fields, each the log-probability of the event the commit
//!    asserts, given the revealed fields
//!    and, for a ∅ only, that the list reached its slot (NECESSARY ADAPTATION for the ∅, a set of
//!    facts of unknown size; see `ChainCall::scores`): c_i = log C_k(x̂_i | revealed) for a hidden
//!    positive field, existence included; for a hidden ∅ at slot j ≥ ĉ (ĉ the drawn count) the stop
//!    hazard log C_k(count = ĉ | count ≥ ĉ, revealed), which a ∅ past ĉ inherits because it
//!    follows from that stop with certainty. Revealed predicted fields of the active block get
//!    the held-row leave-one-out in the same forms (owner, 2026-10-19: "Remasking (revision) is
//!    learned, not a fixed rule"; revision stays inside the active block, the 2026-11-20
//!    approved deviation from D2 in `docs/references/soft_diffusion.md`):
//!    r_f = log C_k^{(f)}(v_f | revealed ∖ f) for a positive value, and for a
//!    revealed ∅ at slot e the hazard log C_k(count = e | count ≥ e, revealed ∖ f): its own stop
//!    bound leaves the condition and the next-lowest revealed ∅ still bounds. All on this call's
//!    circuit;
//! 4. width w_k = ⌈|U| / (M − k + 1)⌉ over the block's hidden fields U, the uniform schedule that
//!    completes the block at its M-th call (S2's tokens per step: 32 / M), is Algorithm 3's
//!    candidate width w; the active block's revealed predicted fields and its hidden fields are
//!    ranked together by score (a revealed value first on equal scores) and the top
//!    |revealed predicted| + w_k keep or take a place. Revealed fields outside it are re-masked
//!    (a re-masked ∅ reopens the fields it implied); hidden fields inside it are the candidates 𝒞;
//! 5. dependence deferral (Algorithm 3 lines 12–19): a single candidate commits; otherwise δ_i of
//!    Eq. (12) on C_k given the kept revealed set, the candidates with δ_i < τ commit with their
//!    values in x̂, and if none qualifies the one of lowest δ; the rest stay hidden (deferred) and
//!    are reconsidered at the next call. τ is the setting `dependence_threshold`.
//!
//! The form used before (the w_k candidates of lowest δ commit) is kept only in the tests, for
//! comparison.
use std::collections::BTreeMap;
pub(crate) use dre_relations::chain_circuit::BLOCK_POSITIONS;
use dre_relations::chain_circuit::{CHAIN_FIELDS,DocumentSample,FieldRef,RELATION};
use dre_relations::plan::CanvasEnd;

/// The value of a field: a positive value (a relation, or a canonical endpoint boundary or NONE),
/// or ∅ (EMPTY / ⊥).
#[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord)]
pub(crate) enum FieldValue {Empty,Value(usize)}

/// A field's coordinate in a drawn document; slots from `count` on are ∅.
pub(crate) fn drawn_value(sample:&DocumentSample,field:FieldRef)->FieldValue {
    if field.slot<sample.count {FieldValue::Value(sample.facts[field.slot][field.field])} else {FieldValue::Empty}
}

/// What the call's circuit answers for one document (plan §B1 `ChainCall`, one document).
pub(crate) trait CallLaw {
    /// x̂ ∼ C_k(· | condition), agreeing with every revealed value.
    fn draw(&mut self,condition:&Condition)->Result<DocumentSample,String>;
    /// The value of `field` in the last draw `draw`: its coordinate unless the law completes
    /// coordinates to values (endpoint tokens to canonical boundaries by the byte inside the token).
    fn value(&self,draw:&DocumentSample,field:FieldRef)->FieldValue {drawn_value(draw,field)}
    /// c_i for each of `hidden` and r_f for each of `revealed` (revealed positive values), in their orders.
    fn scores(&mut self,condition:&Condition,draw:&DocumentSample,hidden:&[FieldRef],revealed:&[FieldRef])
        ->Result<(Vec<f64>,Vec<f64>),String>;
    /// r_f of the revealed ∅ `field` at slot e: the stop hazard log C_k(count = e | count ≥ e,
    /// condition), `condition` being every other revealed field.
    fn revealed_empty(&mut self,condition:&Condition,field:FieldRef)->Result<f64,String>;
    /// δ_i of Eq. (12) for each candidate, given `condition` (the kept revealed set).
    fn dependence(&mut self,condition:&Condition,draw:&DocumentSample,candidates:&[FieldRef])->Result<Vec<f64>,String>;
}

/// The conditioning event of one document in the chain's terms: positive values (supplied and
/// revealed), the stop bound of a revealed ∅ and the last slot a positive value keeps running.
#[derive(Debug,Clone,PartialEq,Eq,Default)]
pub(crate) struct Condition {
    pub values:BTreeMap<FieldRef,usize>,
    pub stopped_by:Option<usize>,
    pub continues_through:Option<usize>,
}

/// One document's state on one trajectory.
#[derive(Debug,Clone,PartialEq)]
pub(crate) struct TrajectoryState {
    /// The canvas: its slots (the last one cut by an open edge) and its end; `cap` the document's
    /// capacity.
    pub slots:usize,
    pub end:CanvasEnd,
    pub cap:usize,
    pub supplied:BTreeMap<FieldRef,usize>,
    pub revealed:BTreeMap<FieldRef,FieldValue>,
    /// The score each revealed field had when it was committed (c_i), for the re-masking report.
    pub committed_scores:BTreeMap<FieldRef,f64>,
    /// The value each field had when it was last re-masked.
    pub remasked_values:BTreeMap<FieldRef,FieldValue>,
    /// Chain positions per block: `BLOCK_POSITIONS` (the tests use shorter blocks on small toys).
    pub block:usize,
    /// The calls each block has had.
    pub block_calls:BTreeMap<usize,usize>,
}

impl TrajectoryState {
    /// A trajectory at one block of `block` positions on a document of `cap` slots.
    pub(crate) fn new(cap:usize,block:usize,supplied:BTreeMap<FieldRef,usize>)->Self {
        let (slots,end)=CanvasEnd::canvas(1,block,cap);
        Self {slots,end,cap,supplied,revealed:BTreeMap::new(),committed_scores:BTreeMap::new(),remasked_values:BTreeMap::new(),
            block,block_calls:BTreeMap::new()}
    }
    /// Whether the canvas must grow before the next call: it is open, no revealed ∅ has ended the
    /// list, and the active block lies past its edge or no field of the canvas is hidden.
    pub(crate) fn grows(&self)->bool {
        let CanvasEnd::Open{edge}=self.end else {return false};
        self.stop_bound().is_none()&&self.active_block().is_none_or(|block|block*self.block>=edge)
    }
    /// One more block on the canvas (the cap once it holds every slot).
    pub(crate) fn grow(&mut self) {
        let CanvasEnd::Open{edge}=self.end else {panic!("a capped canvas never grows")};
        (self.slots,self.end)=CanvasEnd::canvas(edge.div_ceil(self.block)+1,self.block,self.cap);
    }
    /// The block of a field's chain position slot·5 + field.
    pub(crate) fn block_of(&self,field:FieldRef)->usize {(field.slot*CHAIN_FIELDS+field.field)/self.block}
    /// The active block: the block of the first hidden field in chain order; none once the list
    /// is complete.
    pub(crate) fn active_block(&self)->Option<usize> {self.hidden().first().map(|&field|self.block_of(field))}
    fn fields(&self)->impl Iterator<Item=FieldRef> {
        (0..self.slots).flat_map(|slot|(0..CHAIN_FIELDS).map(move |field|FieldRef{slot,field}))
    }
    /// The lowest slot holding a revealed ∅.
    pub(crate) fn stop_bound(&self)->Option<usize> {
        self.revealed.iter().filter(|(_,value)|**value==FieldValue::Empty).map(|(field,_)|field.slot).min()
    }
    /// Implied ∅ under `bound`: past the stop bound, or at its slot and not itself revealed there.
    fn implied(&self,bound:Option<usize>,field:FieldRef)->bool {
        bound.is_some_and(|bound|field.slot>bound||(field.slot==bound&&!self.revealed.contains_key(&field)))
    }
    /// Fields implied ∅ by the revealed ∅ of lowest slot.
    pub(crate) fn implied_fields(&self)->usize {
        let bound=self.stop_bound();
        self.fields().filter(|&field|self.implied(bound,field)).count()
    }
    /// Revealed predicted fields that compete for places (not implied).
    pub(crate) fn predicted(&self)->Vec<FieldRef> {
        let bound=self.stop_bound();
        self.revealed.keys().copied().filter(|&field|!self.implied(bound,field)).collect()
    }
    pub(crate) fn hidden(&self)->Vec<FieldRef> {
        let bound=self.stop_bound();
        self.fields().filter(|&field|!self.supplied.contains_key(&field)&&!self.revealed.contains_key(&field)&&!self.implied(bound,field)).collect()
    }
    pub(crate) fn condition(&self)->Condition {
        let mut values=self.supplied.clone();
        for field in self.predicted() {if let FieldValue::Value(value)=self.revealed[&field] {values.insert(field,value);}}
        let continues_through=values.keys().map(|field|field.slot).max();
        Condition {values,stopped_by:self.stop_bound(),continues_through}
    }
    /// The condition of every revealed field but `field` (its leave-one-out).
    fn condition_without(&self,field:FieldRef)->Condition {
        let mut rest=self.clone();
        rest.revealed.remove(&field);
        rest.condition()
    }
    /// The final document after the last call: its positive slots, in chain order. Every slot
    /// before the stop bound (or the capacity) holds five positive values.
    pub(crate) fn document(&self)->Result<Vec<[usize;CHAIN_FIELDS]>,String> {
        if self.grows() {return Err("the canvas is open: the list continues past it".into());}
        let end=self.stop_bound().unwrap_or(self.slots);
        (0..end).map(|slot|{
            let mut fact=[0;CHAIN_FIELDS];
            for (field,value) in fact.iter_mut().enumerate() {
                let at=FieldRef{slot,field};
                *value=match (self.supplied.get(&at),self.revealed.get(&at)) {
                    (Some(&value),_)|(None,Some(&FieldValue::Value(value)))=>value,
                    _=>return Err(format!("slot {slot} field {field} is not a positive value after the last call")),
                };
            }
            Ok(fact)
        }).collect()
    }
}

/// What one call did to one document, for the per-call report.
#[derive(Debug,Clone,Default,PartialEq)]
pub(crate) struct CallReport {
    /// The active block and its call (0-based) at this call; the block's hidden fields when the
    /// call starts, the schedule's width w_k, the block's revealed predicted fields (every
    /// revealed predicted field once the list is complete).
    pub block:usize,pub block_call:usize,pub hidden:usize,pub width:usize,pub revealed:usize,
    /// Fields re-masked, of them positive values; candidates 𝒞; committed; deferred.
    pub remasked:Vec<FieldRef>,pub remasked_positive:usize,pub candidates:usize,
    pub committed:Vec<(FieldRef,FieldValue)>,pub deferred:usize,
    /// Committed ∅ values; fields newly implied by them.
    pub empty_commits:usize,pub implied:usize,
    /// Committed fields an earlier call had re-masked: with another value, with the same one.
    pub returned_changed:usize,pub returned_same:usize,
    /// δ over 𝒞: sum and maximum; δ of the committed fields: sum.
    pub dependence_sum:f64,pub dependence_max:f64,pub committed_dependence_sum:f64,
    /// Re-masking competition: kept fields (count, Σ score at commit, Σ r_f now) and the same
    /// for the re-masked fields; candidates' Σ c_i.
    pub kept_fields:usize,pub kept_commit_sum:f64,pub kept_now_sum:f64,
    pub remasked_commit_sum:f64,pub remasked_now_sum:f64,pub candidate_sum:f64,
    /// Hidden fields whose drawn value is positive; the largest c_i among them and among the
    /// hidden ∅ fields; the score of the last place.
    pub positive_hidden:usize,pub best_positive:Option<f64>,pub best_empty:Option<f64>,pub place_cutoff:Option<f64>,
}

/// One reverse call on one document; `law` is this call's circuit, `steps` the step cap M of a
/// block, `threshold` the dependence threshold τ. Nothing happens once no field is hidden (the
/// list is complete).
pub(crate) fn reverse_call(state:&mut TrajectoryState,law:&mut impl CallLaw,steps:usize,threshold:f64)->Result<CallReport,String> {
    if steps==0 {return Err("a block needs at least one call".into());}
    let Some(block)=state.active_block() else {return Ok(CallReport {revealed:state.predicted().len(),..CallReport::default()});};
    if state.grows() {return Err("the active block lies past the canvas: grow it first".into());}
    // Completed blocks are fixed context: only the active block's revealed fields compete.
    let revealed=state.predicted().into_iter().filter(|&field|state.block_of(field)==block).collect::<Vec<_>>();
    let hidden=state.hidden().into_iter().filter(|&field|state.block_of(field)==block).collect::<Vec<_>>();
    let calls=state.block_calls.entry(block).or_insert(0);
    let call=*calls;
    *calls+=1;
    let mut report=CallReport {block,block_call:call,hidden:hidden.len(),revealed:revealed.len(),..CallReport::default()};
    let condition=state.condition();
    let draw=law.draw(&condition)?;
    if let Some((field,_))=condition.values.iter().find(|&(&field,&value)|state.supplied.get(&field).is_none()&&law.value(&draw,field)!=FieldValue::Value(value)) {
        return Err(format!("the joint draw disagrees with the revealed value at slot {} field {}",field.slot,field.field));
    }
    // The block's last call (Algorithm 3 lines 8–9).
    if call+1>=steps {
        report.width=hidden.len();
        let commits=as_commits(law,&draw,hidden.iter().map(|&field|(field,f64::NAN)));
        commit(state,&mut report,commits);
        return Ok(report);
    }
    let positive=revealed.iter().copied().filter(|field|state.revealed[field]!=FieldValue::Empty).collect::<Vec<_>>();
    let (confidence,positive_scores)=law.scores(&condition,&draw,&hidden,&positive)?;
    if confidence.len()!=hidden.len()||positive_scores.len()!=positive.len() {
        return Err("call scores do not match the fields".into());
    }
    let mut positive_scores=positive_scores.into_iter();
    let remask=revealed.iter().map(|&field|match state.revealed[&field] {
        FieldValue::Empty=>law.revealed_empty(&state.condition_without(field),field),
        FieldValue::Value(_)=>Ok(positive_scores.next().expect("one score per revealed positive value")),
    }).collect::<Result<Vec<_>,_>>()?;
    if confidence.iter().chain(&remask).any(|score|score.is_nan()) {
        return Err("call scores are not numbers".into());
    }
    for (&field,&score) in hidden.iter().zip(&confidence) {
        let best=if law.value(&draw,field)==FieldValue::Empty {&mut report.best_empty}
            else {report.positive_hidden+=1;&mut report.best_positive};
        *best=Some(best.map_or(score,|value:f64|value.max(score)));
    }
    report.width=hidden.len().div_ceil(steps-call);
    let places=revealed.len()+report.width;
    // One ranking over both kinds: score descending, a revealed value first, then field order.
    let mut ranked=revealed.iter().zip(&remask).map(|(&field,&score)|(score,true,field))
        .chain(hidden.iter().zip(&confidence).map(|(&field,&score)|(score,false,field))).collect::<Vec<_>>();
    ranked.sort_by(|a,b|b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    let (inside,outside)=ranked.split_at(places.min(ranked.len()));
    report.place_cutoff=inside.last().map(|entry|entry.0);
    // A drawn ∅ at an endpoint commits as its slot's relation EMPTY; one candidate per field.
    let candidates=as_commits(law,&draw,inside.iter().filter(|entry|!entry.1).map(|&(score,_,field)|(field,score)))
        .into_iter().map(|(field,_,score)|(field,score)).collect::<Vec<_>>();
    let now:BTreeMap<_,_>=revealed.iter().copied().zip(remask.iter().copied()).collect();
    for &(score,is_revealed,field) in outside {
        if !is_revealed {continue;}
        let value=state.revealed.remove(&field).expect("revealed field");
        report.remasked_commit_sum+=state.committed_scores.remove(&field).unwrap_or(f64::NAN);
        report.remasked_now_sum+=score;
        if let FieldValue::Value(_)=value {report.remasked_positive+=1;}
        state.remasked_values.insert(field,value);
        report.remasked.push(field);
    }
    for &(_,is_revealed,field) in inside {
        if is_revealed {
            report.kept_fields+=1;
            report.kept_commit_sum+=state.committed_scores.get(&field).copied().unwrap_or(f64::NAN);
            report.kept_now_sum+=now[&field];
        }
    }
    report.candidates=candidates.len();
    report.candidate_sum=candidates.iter().map(|(_,score)|score).sum();
    let fields=candidates.iter().map(|&(field,_)|field).collect::<Vec<_>>();
    let dependence=if fields.len()>1 {law.dependence(&state.condition(),&draw,&fields)?} else {vec![0.0;fields.len()]};
    if dependence.len()!=fields.len()||dependence.iter().any(|value|value.is_nan()) {
        return Err("dependence scores do not match the candidates or are not numbers".into());
    }
    report.dependence_sum=dependence.iter().sum();
    report.dependence_max=dependence.iter().copied().fold(0.0,f64::max);
    // Lowest δ first, then the higher confidence, then field order: the fallback when no δ < τ.
    let lowest=(0..fields.len()).min_by(|&a,&b|dependence[a].total_cmp(&dependence[b])
        .then(candidates[b].1.total_cmp(&candidates[a].1)).then(fields[a].cmp(&fields[b])));
    let mut chosen=(0..fields.len()).filter(|&i|dependence[i]<threshold).collect::<Vec<_>>();
    if chosen.is_empty() {chosen.extend(lowest);}
    report.deferred=fields.len()-chosen.len();
    report.committed_dependence_sum=chosen.iter().map(|&i|dependence[i]).sum();
    let commits=chosen.into_iter().map(|i|(fields[i],law.value(&draw,fields[i]),candidates[i].1)).collect::<Vec<_>>();
    commit(state,&mut report,commits);
    Ok(report)
}

/// The commits of `chosen` fields at their drawn values, in order: a drawn ∅ at an endpoint of slot
/// j becomes the relation EMPTY at slot j (a slot's ⊥ endpoints follow from its relation), and a
/// field already listed is not listed again.
fn as_commits(law:&impl CallLaw,draw:&DocumentSample,chosen:impl Iterator<Item=(FieldRef,f64)>)->Vec<(FieldRef,FieldValue,f64)> {
    let mut commits=Vec::<(FieldRef,FieldValue,f64)>::new();
    for (field,score) in chosen {
        let value=law.value(draw,field);
        let field=if value==FieldValue::Empty {FieldRef{slot:field.slot,field:RELATION}} else {field};
        if !commits.iter().any(|&(listed,_,_)|listed==field) {commits.push((field,value,score));}
    }
    commits
}

fn commit(state:&mut TrajectoryState,report:&mut CallReport,commits:Vec<(FieldRef,FieldValue,f64)>) {
    let implied_before=state.implied_fields();
    for (field,value,score) in commits {
        if let Some(old)=state.remasked_values.remove(&field) {
            if old==value {report.returned_same+=1;} else {report.returned_changed+=1;}
        }
        if value==FieldValue::Empty {report.empty_commits+=1;}
        state.revealed.insert(field,value);
        state.committed_scores.insert(field,score);
        report.committed.push((field,value));
    }
    report.implied=state.implied_fields().saturating_sub(implied_before);
}

#[cfg(test)]
#[path="reverse_tests.rs"]
mod tests;
