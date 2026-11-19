//! Count-node objective of the attached pass (docs/soft_masked_diffusion_design.md §B3, §B5, §B6).
//!
//! Per document the count node's law is evaluated on the host in f64 from the attached step's
//! slot masses, root prior and event factors. The attached step already conditions on the
//! revealed fields of x_j (indicator evidence in its leaves; count limits in the count node), so
//! with N logical documents and K steps (one drawn time j per document):
//!   loss = (K/N) [-log P(x_0,R_j | x_j, m)] + (1/N) log r,
//! where R_j are the fields revealed by the step j -> j-1 (the fields with reveal time j) and r is
//! the frozen alias completion's probability. A positive field of slot i in R_j makes slots 0..i
//! positive (C > i); slots of that prefix outside R_j keep their own positive factor. An EMPTY
//! field (relation EMPTY or endpoint ⊥) of slot e in R_j states C <= e. The count is not its own
//! field: it is pinned down only through relation and endpoint reveals (§B6, §A9).
//!
//! Shared parameters receive the exact gradient through a linear surrogate in the attached count
//! inputs; the circuit's intrinsic weights receive the same objective's Eq.(9) flows at K/N
//! (positive channel: the event with the revealed conditioning; negative channel: the revealed
//! conditioning alone). Count-specific parameters receive the event's analytically marginalised
//! gradient only on exhaustive documents (H050); a partial document's lower limit C >= L changes
//! no count-specific parameter or optimizer state.
use super::*;
use dre_relations::count_node::log_add;
use dre_relations::joint_circuit::CountFlowSeeds;
use crate::counted::{DocumentCount,SlotSets};
use crate::train::count_network::{CountNetwork,CountUpdate};
#[path="production_count_tuples.rs"]
mod tuples;
pub(super) use tuples::TupleScorer;

/// One document of the attached pass: the step event R_j in count-node terms.
pub(super) struct CountTerm {
    pub row:usize,pub document:usize,
    /// Logical slots below `positive` carry the event's positive part; `event_slots[i]` marks
    /// those with a field in R_j (their factor is an event group), the others are positive only.
    pub event_slots:Vec<bool>,
    /// Smallest slot with an EMPTY field in R_j (C <= that slot), if any.
    pub empty:Option<usize>,
    /// log r of the document's alias completion (0 without alternatives to choose).
    pub log_r:f64,
    /// The count is observed (exhaustive source): the event's gradient reaches the count network.
    pub exhaustive:bool,
}
impl CountTerm {
    /// No field is revealed by this step: the term is zero and adds no gradient or flow.
    pub fn is_empty(&self)->bool {self.event_slots.is_empty()&&self.empty.is_none()}
}

/// Host values of one document at the attached state (natural logarithms): the step's event
/// NLL -log P(x_0,R_j | x_j, m), NaN for a document without a revealed field this step.
#[derive(Clone,Copy,Debug)]
pub(super) struct CountValues {pub step:f64}

pub(super) struct CountObjective {
    /// Value-correct attached loss: its value is the weighted objective, its gradient the shared one.
    pub loss:Tensor<1>,
    pub denoising_loss:f64,
    pub values:Vec<CountValues>,
    /// Reused by tuple auxiliaries at this same attached state, without another host readback.
    pub inputs:Vec<Vec<CountInputs>>,
    pub flows:Option<dre_relations::joint_circuit::LogCircuitFlows>,
}

fn rows(values:Vec<f32>,width:usize)->Vec<Vec<f64>> {host_rows(values,width)}

/// Log coefficient tensor `[n, Z, 1]` from accumulated log coefficients (-∞ is a zero
/// coefficient). `None` when all are zero.
fn seed(values:&[f64],shape:[usize;3],device:&Device)->Option<Tensor<3>> {
    values.iter().any(|&value|value>f64::NEG_INFINITY).then(||Tensor::<3>::from_data(TensorData::new(
        values.iter().map(|&value|value as f32).collect::<Vec<_>>(),shape),device))
}

/// cell ← log(e^cell + weight · e^log_value), with `log_weight` = log weight.
fn accumulate(cell:&mut f64,log_weight:f64,log_value:f64) {*cell=log_add(*cell,log_weight+log_value);}

/// Σ coefficient · input over finite inputs (an impossible input has zero coefficient).
fn linear<const D:usize>(input:Tensor<D>,coefficients:Vec<f32>,device:&Device)->Tensor<1> {
    let dims=input.dims();
    let coefficients=Tensor::<D>::from_data(TensorData::new(coefficients,dims),device);
    let finite=input.clone().is_finite();
    (input.mask_fill(finite.bool_not(),0.0)*coefficients).sum()
}

/// The count event of one term: C in `0..=empty`, slots below `event_slots.len()` positive, the
/// R_j slots restricted to their event factor and the others at their own positive factor.
pub(super) fn step_event(term:&CountTerm,inputs:&CountInputs,factor:impl Fn(usize)->Option<Vec<f64>>)->Result<CountEvent,String> {
    let roots=inputs.roots();
    let prefix=term.event_slots.iter().enumerate().map(|(slot,&event)|if event {
        factor(slot).ok_or_else(||"count event missing for a revealed slot".to_string())
    } else {
        Ok(inputs.positive.get(slot).cloned().unwrap_or_else(||vec![inputs.unmaterialised;roots]))
    }).collect::<Result<Vec<_>,String>>()?;
    Ok(CountEvent {min:0,max:term.empty.unwrap_or(inputs.capacity()).min(inputs.capacity()),prefix})
}

#[allow(clippy::too_many_arguments)]
pub(super) fn count_objective(step:&dre_relations::TripletStep,sets:&SlotSets,state:&MaskedState,terms:&[CountTerm],
    counts:&[Vec<DocumentCount>],network:&CountNetwork,events:(&JointGoldEvents,&[Vec<[usize;4]>]),
    logical_documents:usize,flows:bool,update:&mut CountUpdate)->Result<CountObjective,String> {
    let device=step.hidden.device();let flow_device=step.hidden.clone().inner().device();
    let [batch,queries,_]=step.hidden.dims();let owners=batch*queries;
    let inputs=crate::counted::count_inputs(step,sets,state,counts,network)?;
    let roots=inputs.first().and_then(|row|row.first()).map_or(1,|inputs|inputs.roots());
    let documents=sets.sizes.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let (event_tensors,event_bytes)=events;
    let event_factors=(event_tensors.groups>0).then(||step.count_raw_event_factors(event_tensors,event_bytes));
    let event_rows=event_factors.as_ref().map_or_else(Vec::new,|factors|rows(host(factors.clone().inner()),roots));
    // Event group of each owner: one group per owner with a field in R_j.
    let mut group_of=vec![None;owners];
    for (group,&owner) in event_tensors.group_owners().iter().enumerate() {group_of[owner as usize]=Some(group);}
    let mut positive=vec![0.0f32;owners*roots];let mut empty=positive.clone();
    let mut root=vec![0.0f32;batch*documents*roots];
    let mut event_coefficients=vec![0.0f32;event_rows.len()*roots];
    // Flow coefficients per channel, accumulated as logs so a rare tail keeps its exact value:
    // positive mass, EMPTY mass, base positive, base EMPTY; events.
    let none=||vec![f64::NEG_INFINITY;owners*roots];
    let mut slot_seeds=[[none(),none()],[none(),none()],[none(),none()],[none(),none()]];
    let mut event_seeds=[vec![f64::NEG_INFINITY;event_rows.len()*roots],vec![f64::NEG_INFINITY;event_rows.len()*roots]];
    if terms.iter().any(|term|term.exhaustive&&!term.is_empty())&&update.gradient.is_empty() {update.gradient=vec![0.0;network.parameters.len()];}
    let share=1.0/logical_documents.max(1) as f64;
    // One drawn time per document: the uniform time needs weight K (§B3).
    let weight=share*dre_relations::triplet_head::TRIPLET_STEPS as f64;
    let mut denoising_loss=0.0;let mut values=Vec::with_capacity(terms.len());
    for term in terms {
        let inputs=&inputs[term.row][term.document];
        let rows=inputs.materialised();
        update.documents+=1;update.rows+=rows as f64;
        if term.exhaustive {update.exhaustive_documents+=1;} else {update.partial_documents+=1;}
        denoising_loss+=share*term.log_r;
        if term.is_empty() {values.push(CountValues {step:f64::NAN});update.unrevealed_documents+=1;continue;}
        let owner=|slot:usize|sets.owner(term.row,term.document,slot).ok_or("count term slot outside its set");
        let group=|slot:usize|owner(slot).ok().and_then(|owner|group_of[owner]);
        let event=step_event(term,inputs,|slot|group(slot).map(|group|event_rows[group].clone()))?;
        let nll=-inputs.event_log_probability(&event);
        if !nll.is_finite() {return Err("non-finite triplet objective: the step's revealed gold fields have zero probability".into());}
        values.push(CountValues {step:nll});
        denoising_loss+=weight*nll;
        if term.exhaustive {update.exhaustive_step_nll+=nll;} else {update.partial_step_nll+=nll;}
        update.step_nll_max=update.step_nll_max.max(nll);
        let gradient=inputs.event_gradient(&event);
        // Count-specific parameters: the event's marginalised gradient, only where the count is observed.
        if term.exhaustive {
            let count=&counts[term.row][term.document];
            let summary=crate::counted::count_summary(state,sets,term.row,term.document,count.capacity);
            let input=crate::train::count_network::CountInput {features:&count.features,tokens:count.tokens,summary};
            network.accumulate(&input,inputs.capacity(),&gradient.kappa,weight,&mut update.gradient)?;
        }
        for z in 0..roots {root[((term.row*documents)+term.document)*roots+z]+=(weight*gradient.root[z]) as f32;}
        for slot in 0..rows {
            let at=owner(slot)?*roots;
            for z in 0..roots {positive[at+z]+=(weight*gradient.positive[slot][z]) as f32;empty[at+z]+=(weight*gradient.empty[slot][z]) as f32;}
        }
        // A prefix slot outside R_j holds its own positive factor: its prefix gradient is that factor's.
        for (slot,row) in gradient.prefix.iter().enumerate() {
            match group(slot) {
                Some(group) if term.event_slots[slot]=>for z in 0..roots {event_coefficients[group*roots+z]+=(weight*row[z]) as f32;},
                _ if slot<rows=>{let at=owner(slot)?*roots;for z in 0..roots {positive[at+z]+=(weight*row[z]) as f32;}}
                _=>{}
            }
        }
        if flows {
            let all=inputs.posterior(&CountEvent::unconstrained(inputs.capacity()));let this=inputs.posterior(&event);
            let (this_roots,this_positive,this_empty)=(this.log_roots(),this.log_positive_roots(rows),this.log_empty_roots(rows));
            let (all_positive,all_empty)=(all.log_positive_roots(rows),all.log_empty_roots(rows));
            let log_weight=weight.ln();
            for (slot,&revealed) in term.event_slots.iter().enumerate() {
                if !revealed {continue;}
                let (at,group)=(owner(slot)?*roots,group(slot).expect("event group exists"));
                for z in 0..roots {
                    accumulate(&mut event_seeds[0][group*roots+z],log_weight,this_roots[z]);
                    accumulate(&mut slot_seeds[2][1][at+z],log_weight,this_roots[z]);
                }
            }
            for slot in 0..rows {
                let at=owner(slot)?*roots;
                for z in 0..roots {
                    accumulate(&mut slot_seeds[0][1][at+z],log_weight,all_positive[slot][z]);
                    accumulate(&mut slot_seeds[1][1][at+z],log_weight,all_empty[slot][z]);
                    accumulate(&mut slot_seeds[2][0][at+z],log_weight,all_positive[slot][z]);
                    accumulate(&mut slot_seeds[3][0][at+z],log_weight,all_empty[slot][z]);
                    if !term.event_slots.get(slot).copied().unwrap_or(false) {
                        accumulate(&mut slot_seeds[0][0][at+z],log_weight,this_positive[slot][z]);
                        accumulate(&mut slot_seeds[1][0][at+z],log_weight,this_empty[slot][z]);
                        accumulate(&mut slot_seeds[2][1][at+z],log_weight,this_positive[slot][z]);
                        accumulate(&mut slot_seeds[3][1][at+z],log_weight,this_empty[slot][z]);
                    }
                }
            }
        }
    }
    let prepared=step.prepared();
    let (positive_mass,empty_mass)=prepared.count_slot_masses();
    let mut surrogate=linear(positive_mass,positive,&device)+linear(empty_mass,empty,&device)
        +linear(prepared.root_log_prior(),root,&device);
    if let Some(factors)=event_factors {surrogate=surrogate+linear(factors,event_coefficients,&device);}
    let value=Tensor::<1>::from_data(TensorData::new(vec![denoising_loss as f32],[1]),&device);
    let loss=surrogate.clone()-surrogate.detach()+value;
    let flows=if flows {
        let shape=[owners,roots,1];
        let pair=|channels:&[Vec<f64>;2]|[seed(&channels[0],shape,&flow_device),seed(&channels[1],shape,&flow_device)];
        let seeds=CountFlowSeeds {positive:pair(&slot_seeds[0]),empty:pair(&slot_seeds[1]),
            base_positive:pair(&slot_seeds[2]),base_empty:pair(&slot_seeds[3])};
        let groups=event_rows.len();
        let event_seeds=[seed(&event_seeds[0],[groups,roots,1],&flow_device),seed(&event_seeds[1],[groups,roots,1],&flow_device)];
        Some(step.count_flows(&seeds,&[(event_tensors,event_bytes,event_seeds)])?)
    } else {None};
    Ok(CountObjective {loss,denoising_loss,values,inputs,flows})
}
