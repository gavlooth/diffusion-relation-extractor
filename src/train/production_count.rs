//! H049 count-node objective of the attached pass (docs/true_soft_diffusion_design.md §23).
//!
//! Per document the count node's law is evaluated on the host in f64 from the attached step's
//! slot masses, root prior and event factors. The loss is
//!   direct branch: (K/N) [J(shared, sg(count); X) + O(sg(shared), count; B) - sg(O)] + log r(X)/N,
//!   own branch:    (1/N) O(shared, count; B),
//! with J = -log P(X | s_j) and O = -log P(B | s_j) (N logical documents, K steps; each branch
//! is drawn with probability 1/2, hence the factor 2 below). Shared parameters receive the exact
//! gradient through a linear surrogate in the attached count inputs on both branches and every
//! document. Count-specific parameters receive O's analytically marginalised gradient (no sampled
//! completion enters it) only on documents whose count is observed (exhaustive sources); a
//! partial document's lower limit C >= L truncates its completion and changes no count-specific
//! parameter or optimizer state (H050). The loss value is unchanged. The circuit's intrinsic
//! weights receive the same objective's Eq.(9) flows.
use super::*;
use dre_relations::count_node::CountPosterior;
use dre_relations::joint_circuit::CountFlowSeeds;
use crate::counted::{DocumentCount,SlotSets};
use crate::train::count_network::{CountNetwork,CountUpdate};
#[path="production_count_tuples.rs"]
mod tuples;
pub(super) use tuples::TupleScorer;

/// One document of the attached pass.
pub(super) struct CountTerm {
    pub row:usize,pub document:usize,
    /// Direct branch: the clean count C of the completed document X.
    pub direct:Option<usize>,
    /// Matched gold facts L (prefix slots 0..L).
    pub facts:usize,
    pub exhaustive:bool,
    /// log r(X) of the canonical completion (direct branch).
    pub log_r:f64,
}

/// Host values of one document at the attached state (natural logarithms).
#[derive(Clone,Copy,Debug)]
pub(super) struct CountValues {pub complete:f64,pub observed:f64,pub positive:f64,pub log_r:f64}

pub(super) struct CountObjective {
    /// Value-correct attached loss: its value is the weighted objective, its gradient the shared one.
    pub loss:Tensor<1>,
    pub direct_bound:f64,pub own_loss:f64,
    pub values:Vec<CountValues>,
    /// Reused by tuple auxiliaries at this same attached state, without another host readback.
    pub inputs:Vec<Vec<CountInputs>>,
    pub flows:Option<dre_relations::joint_circuit::LogCircuitFlows>,
}

fn rows(values:Vec<f32>,width:usize)->Vec<Vec<f64>> {host_rows(values,width)}

/// Log coefficient tensor `[n, Z, 1]`; zero coefficients are -infinity. `None` when all are zero.
fn seed(values:&[f64],shape:[usize;3],device:&Device)->Option<Tensor<3>> {
    values.iter().any(|&value|value>0.0).then(||Tensor::<3>::from_data(TensorData::new(
        values.iter().map(|&value|if value>0.0 {value.ln() as f32} else {f32::NEG_INFINITY}).collect::<Vec<_>>(),shape),device))
}

/// Σ coefficient · input over finite inputs (an impossible input has zero coefficient).
fn linear<const D:usize>(input:Tensor<D>,coefficients:Vec<f32>,device:&Device)->Tensor<1> {
    let dims=input.dims();
    let coefficients=Tensor::<D>::from_data(TensorData::new(coefficients,dims),device);
    let finite=input.clone().is_finite();
    (input.mask_fill(finite.bool_not(),0.0)*coefficients).sum()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn count_objective(step:&dre_relations::TripletStep,sets:&SlotSets,terms:&[CountTerm],
    counts:&[Vec<DocumentCount>],network:&CountNetwork,complete:(&JointGoldEvents,&[Vec<[usize;4]>]),
    gold:(&JointGoldEvents,&[Vec<[usize;4]>]),
    logical_documents:usize,flows:bool,update:&mut CountUpdate)->Result<CountObjective,String> {
    let device=step.hidden.device();let flow_device=step.hidden.clone().inner().device();
    let [batch,queries,_]=step.hidden.dims();let owners=batch*queries;
    let inputs=crate::counted::count_inputs(step,sets,counts,network)?;
    let roots=inputs.first().and_then(|row|row.first()).map_or(1,|inputs|inputs.roots());
    let documents=sets.sizes.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let (complete_tensors,complete_bytes)=complete;let (gold_tensors,gold_bytes)=gold;
    let complete_factors=(complete_tensors.groups>0).then(||step.count_raw_event_factors(complete_tensors,complete_bytes));
    let gold_factors=(gold_tensors.groups>0).then(||step.count_raw_event_factors(gold_tensors,gold_bytes));
    let host_factors=|factors:&Option<Tensor<2>>|factors.as_ref().map_or_else(Vec::new,|factors|rows(host(factors.clone().inner()),roots));
    let (complete_rows,gold_rows)=(host_factors(&complete_factors),host_factors(&gold_factors));
    // Event group of each owner: one group per evented owner.
    let group_of=|events:&JointGoldEvents|{let mut map=vec![None;owners];
        for (group,&owner) in events.group_owners().iter().enumerate() {map[owner as usize]=Some(group);}map};
    let (complete_group,gold_group)=(group_of(complete_tensors),group_of(gold_tensors));
    let mut positive=vec![0.0f32;owners*roots];let mut empty=positive.clone();
    let mut root=vec![0.0f32;batch*documents*roots];
    let mut complete_coefficients=vec![0.0f32;complete_rows.len()*roots];let mut gold_coefficients=vec![0.0f32;gold_rows.len()*roots];
    // Flow coefficients per channel: positive mass, EMPTY mass, base positive, base EMPTY; events.
    let mut slot_seeds=[[vec![0.0f64;owners*roots],vec![0.0;owners*roots]],[vec![0.0;owners*roots],vec![0.0;owners*roots]],
        [vec![0.0;owners*roots],vec![0.0;owners*roots]],[vec![0.0;owners*roots],vec![0.0;owners*roots]]];
    let mut complete_seeds=[vec![0.0f64;complete_rows.len()*roots],vec![0.0;complete_rows.len()*roots]];
    let mut gold_seeds=[vec![0.0f64;gold_rows.len()*roots],vec![0.0;gold_rows.len()*roots]];
    let observed_documents=terms.iter().any(|term|term.exhaustive);
    if observed_documents&&update.gradient.is_empty() {update.gradient=vec![0.0;network.parameters.len()];}
    let steps=dre_relations::triplet_head::TRIPLET_STEPS as f64;let share=2.0/logical_documents.max(1) as f64;
    let (mut direct_bound,mut own_loss)=(0.0,0.0);let mut values=Vec::with_capacity(terms.len());
    for term in terms {
        let inputs=&inputs[term.row][term.document];let count=&counts[term.row][term.document];
        let materialised=inputs.materialised();
        let owner=|slot:usize|sets.owner(term.row,term.document,slot).ok_or("count term slot outside its set");
        let prefix=|map:&[Option<usize>],table:&[Vec<f64>],slots:usize|(0..slots).map(|slot|{
            let group=map[owner(slot)?].ok_or("count event missing for a prefix slot")?;Ok(table[group].clone())
        }).collect::<Result<Vec<_>,String>>();
        let observed=ObservedCount::new(inputs.capacity(),prefix(&gold_group,&gold_rows,term.facts)?,term.exhaustive);
        let observed_nll=-inputs.event_log_probability(&observed.exact);
        let positive_nll=-inputs.event_log_probability(&observed.partial);
        if !observed_nll.is_finite() {return Err("non-finite triplet objective: observed count event has zero probability".into());}
        // Count-specific parameters: O's marginalised gradient, only where the count is observed.
        let weight=share*if term.direct.is_some() {steps} else {1.0};
        if term.exhaustive {
            let observed_gradient=inputs.event_gradient(&observed.exact);
            network.accumulate(&count.input(),inputs.capacity(),&observed_gradient.kappa,weight,&mut update.gradient)?;
        }
        update.documents+=1;update.materialised+=materialised as f64;
        if term.exhaustive {update.exhaustive_documents+=1;update.exhaustive_observed_nll+=observed_nll;}
        else {update.partial_documents+=1;update.partial_observed_nll+=observed_nll;}
        // Shared parameters and intrinsic flows: J on the direct branch, O on the own branch.
        let (event,uses_complete,complete_nll)=match term.direct {
            Some(clean)=>{
                let event=CountEvent {min:clean,max:clean,prefix:prefix(&complete_group,&complete_rows,clean)?};
                let nll=-inputs.event_log_probability(&event);
                if !nll.is_finite() {return Err("non-finite triplet objective: completed document has zero probability".into());}
                let kind=usize::from(!term.exhaustive);
                update.complete_documents[kind]+=1;update.complete_nll[kind]+=nll;
                update.complete_nll_max[kind]=update.complete_nll_max[kind].max(nll);
                direct_bound+=weight*nll+share*term.log_r;(event,true,nll)
            }
            None=>{own_loss+=weight*observed_nll;(observed.exact.clone(),false,f64::NAN)}
        };
        values.push(CountValues {complete:complete_nll,observed:observed_nll,positive:positive_nll,log_r:term.log_r});
        let gradient=inputs.event_gradient(&event);
        let (map,coefficients,seeds)=if uses_complete {(&complete_group,&mut complete_coefficients,&mut complete_seeds)}
            else {(&gold_group,&mut gold_coefficients,&mut gold_seeds)};
        for z in 0..roots {root[((term.row*documents)+term.document)*roots+z]+=(weight*gradient.root[z]) as f32;}
        for slot in 0..materialised {
            let at=owner(slot)?*roots;
            for z in 0..roots {positive[at+z]+=(weight*gradient.positive[slot][z]) as f32;empty[at+z]+=(weight*gradient.empty[slot][z]) as f32;}
        }
        for (slot,row) in gradient.prefix.iter().enumerate() {
            let group=map[owner(slot)?].expect("prefix group exists");
            for z in 0..roots {coefficients[group*roots+z]+=(weight*row[z]) as f32;}
        }
        if flows {
            let all=inputs.posterior(&CountEvent::unconstrained(inputs.capacity()));let this=inputs.posterior(&event);
            let tails=|posterior:&CountPosterior|posterior.positive_roots(materialised.max(event.prefix.len()));
            let (this_roots,this_tail,all_roots,all_tail)=(this.roots(),tails(&this),all.roots(),tails(&all));
            let prefix=event.prefix.len();
            for slot in 0..prefix {
                let (at,group)=(owner(slot)?*roots,map[owner(slot)?].expect("prefix group exists"));
                for z in 0..roots {
                    seeds[0][group*roots+z]+=weight*this_roots[z];slot_seeds[2][1][at+z]+=weight*this_roots[z];
                }
            }
            for slot in 0..materialised {
                let at=owner(slot)?*roots;
                for z in 0..roots {
                    let (all_positive,all_empty)=(all_tail[slot][z],all_roots[z]-all_tail[slot][z]);
                    slot_seeds[0][1][at+z]+=weight*all_positive;slot_seeds[1][1][at+z]+=weight*all_empty;
                    slot_seeds[2][0][at+z]+=weight*all_positive;slot_seeds[3][0][at+z]+=weight*all_empty;
                    if slot>=prefix {
                        let (this_positive,this_empty)=(this_tail[slot][z],this_roots[z]-this_tail[slot][z]);
                        slot_seeds[0][0][at+z]+=weight*this_positive;slot_seeds[1][0][at+z]+=weight*this_empty;
                        slot_seeds[2][1][at+z]+=weight*this_positive;slot_seeds[3][1][at+z]+=weight*this_empty;
                    }
                }
            }
        }
    }
    let prepared=step.prepared();
    let (positive_mass,empty_mass)=prepared.count_slot_masses();
    let mut surrogate=attribution("count.positive",linear(positive_mass,positive,&device))
        +attribution("count.empty",linear(empty_mass,empty,&device))
        +attribution("count.root",linear(prepared.root_log_prior(),root,&device));
    if let Some(factors)=complete_factors {surrogate=surrogate+attribution("count.complete",linear(factors,complete_coefficients,&device));}
    if let Some(factors)=gold_factors {surrogate=surrogate+attribution("count.gold",linear(factors,gold_coefficients,&device));}
    let value=Tensor::<1>::from_data(TensorData::new(vec![(direct_bound+own_loss) as f32],[1]),&device);
    let loss=surrogate.clone()-surrogate.detach()+value;
    let flows=if flows {
        let shape=[owners,roots,1];
        let pair=|channels:&[Vec<f64>;2]|[seed(&channels[0],shape,&flow_device),seed(&channels[1],shape,&flow_device)];
        let seeds=CountFlowSeeds {positive:pair(&slot_seeds[0]),empty:pair(&slot_seeds[1]),
            base_positive:pair(&slot_seeds[2]),base_empty:pair(&slot_seeds[3])};
        let event_seeds=|channels:&[Vec<f64>;2],groups:usize|[seed(&channels[0],[groups,roots,1],&flow_device),seed(&channels[1],[groups,roots,1],&flow_device)];
        Some(step.count_flows(&seeds,&[(complete_tensors,complete_bytes,event_seeds(&complete_seeds,complete_rows.len())),
            (gold_tensors,gold_bytes,event_seeds(&gold_seeds,gold_rows.len()))])?)
    } else {None};
    Ok(CountObjective {loss,direct_bound,own_loss,values,inputs,flows})
}
