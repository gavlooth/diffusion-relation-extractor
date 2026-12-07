//! Queries of the same local-EMPTY joint used by the likelihood. Positive
//! endpoints are exact (token, byte) aliases; canonical events sum aliases.
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use std::{borrow::Cow,cell::{OnceCell,Ref,RefCell},collections::BTreeMap};
use crate::chain_circuit::*;
use crate::chain_kernels::{Boundary, ChainInputs, Forward, Transfer, backward, forward, likelihood_forward, log_masses, Leaf, SlotProgram};
use crate::chain_gated::GATED_ELEMENTS;
use crate::field_state::FieldReference;
use crate::pointer::PointerEndpoint;
use crate::plan::{boolean,int};

#[cfg(test)]
#[path = "h162_test0/weighted.rs"]
pub(crate) mod h162_weighted;

/// The filtered law for one condition. Both FFBS and posterior queries read
/// the identical conditioned byte and token banks. Repeated draws reuse the tape;
/// posterior queries reuse the kept forward sweep and one backward sweep.
pub struct ConditionPass {
    condition: Vec<ChainEvidence>,
    physical_condition: Option<Vec<ChainEvidence>>,
    /// The pass's evidence is its condition: its sweep is the condition's posterior sweep.
    own: bool,
    call: ChainCall,
    /// The call's banks under the condition; `None` without slots.
    banks: Option<[FieldBank;CHAIN_FIELDS]>,
    inputs: ChainInputs,
    transfer: Transfer,
    forward: Forward,
    generic_draw: OnceCell<GenericDraw>,
    /// The condition's relation and alias laws in chain layout (`swept_posterior`).
    swept: OnceCell<(Tensor<3>,[Tensor<4>;4])>,
    swept_tokens: OnceCell<(Tensor<3>,[Tensor<3>;4])>,
    proposal_aliases: OnceCell<Vec<Vec<(usize,PointerEndpoint)>>>,
    scored: RefCell<Option<ScoredProposal>>,
    right: OnceCell<Vec<(Tensor<2>,Tensor<1>)>>,
}

/// The posterior of one evidence list under itself (`ChainCall::evidence_posterior`): its log
/// evidence per document and the relation and alias laws in head layout, as log masses.
#[derive(Clone,Debug)]
pub struct EvidencePosterior {
    evidence:Vec<ChainEvidence>,log_evidence:Tensor<1>,log_relation:Tensor<3>,log_aliases:[Tensor<4>;4],
}
impl EvidencePosterior {
    pub fn evidence(&self)->&[ChainEvidence] {&self.evidence}

    /// Relation probabilities in physical slot order, including EMPTY.
    pub(crate) fn relation_probabilities(&self) -> Tensor<3> {
        self.log_relation.clone().exp()
    }
}

/// One slot of a document under its own evidence and condition (`ChainCall::slot_queries`).
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct SlotQuery {pub slot:usize,pub evidence:[FieldEvidence;CHAIN_FIELDS],pub condition:[FieldEvidence;CHAIN_FIELDS]}

/// One positive event at a slot, with independent unions of exact pairs for
/// the subject and object. All endpoints are in the physical source layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotRoleQuery {
    pub slot: usize,
    pub relation: usize,
    pub pairs: [Vec<[PointerEndpoint; 2]>; 2],
}

/// The answers of `ChainCall::slot_queries`: the condition's log Z per chain document, the log Z
/// of each log evidence query, and each law query's relation law (local EMPTY at the no-relation
/// class, as in `FieldMarginals::relation`).
#[derive(Clone,Debug)]
pub struct SlotAnswers {pub log_condition:Vec<f64>,pub log_evidence:Vec<f64>,pub relation:Vec<Vec<f64>>}

pub(crate) type HeldMarginLogMasses = Vec<Vec<[Option<(f32, f32)>; CHAIN_FIELDS]>>;

// Limit the transient byte-law tensors of the reduced query, independently of the size of the
// document canvas. The conditioned base call, shared state tables and sweeps already exist.
const HELD_MARGIN_ALIAS_BYTES:usize=32*1024*1024;
const HELD_MARGIN_ALIAS_SETS:usize=3;

fn held_margin_rows(alias_bytes_per_row:usize)->Result<usize,String> {
    let rows=HELD_MARGIN_ALIAS_BYTES/alias_bytes_per_row.saturating_mul(HELD_MARGIN_ALIAS_SETS).max(1);
    if rows==0 {return Err("one held margin row exceeds the byte workspace".into());}
    Ok(rows)
}

struct ScoredProposal {
    sample: ChainSample,
    fields: Vec<Vec<[Option<ProposalEvent>; CHAIN_FIELDS]>>,
}

struct ProposalEvent {
    evidence: FieldEvidence,
    log_probability: f64,
}

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    dre_core::profile::host_readback("chain_queries", || tensor.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 host copy"))
        .into_iter().map(f64::from).collect()
}

fn picked_evidence(
    own: &ChainEvidence,
    fields: Vec<[FieldEvidence; CHAIN_FIELDS]>,
    slots: &[usize],
) -> ChainEvidence {
    ChainEvidence {
        fields,
        absent: own.absent.clone(),
        slot_absent: if own.slot_absent.is_empty() {
            Vec::new()
        } else {
            slots.iter().map(|&slot| own.slot_absent(slot).to_vec()).collect()
        },
        supplied_endpoint_mentions: own.supplied_endpoint_mentions.clone(),
        slot_endpoint_pairs: if own.slot_endpoint_pairs.is_empty() {
            Vec::new()
        } else {
            slots.iter().map(|&slot| own.slot_endpoint_pairs[slot].clone()).collect()
        },
        ordered_endpoints: own.ordered_endpoints,
    }
}

/// Per-row gates and normalisers. A query enters after edge zero, but a normal
/// sweep with a saved boundary currently allocates all five normaliser rows.
fn query_edge_elements(transfer:&Transfer,gate_edges:usize,states:usize,uses_sweep:bool)->usize {
    let edges=transfer.edge_count(gate_edges);
    let normaliser_rows=if edges==1||uses_sweep {edges}else{edges-1};
    gate_edges*transfer.groups*transfer.groups+normaliser_rows*states
}

impl ConditionPass {
    fn new(call:ChainCall,evidence:&[ChainEvidence],condition:&[ChainEvidence])->Self {
        let intrinsic=call.intrinsic();let transfer=call.transfer(&intrinsic);
        let banks=(call.dims().1>0).then(||call.banks(condition));
        let inputs=match &banks {Some(banks)=>call.inputs_with(evidence,condition,banks,None,#[cfg(test)] None),None=>call.inputs(evidence,condition)};
        let forward=forward(&inputs,&intrinsic,&transfer,true);
        Self {call,banks,inputs,transfer,forward,own:evidence==condition,condition:condition.to_vec(),physical_condition:None,generic_draw:OnceCell::new(),
            swept:OnceCell::new(),swept_tokens:OnceCell::new(),proposal_aliases:OnceCell::new(),scored:RefCell::new(None),right:OnceCell::new()}
    }

    /// The β messages entering each slot's EMPTY branch: from the posterior's backward sweep when
    /// it ran first, else from a backward sweep of their own.
    fn right(&self)->&Vec<(Tensor<2>,Tensor<1>)> {
        self.right.get_or_init(||backward(&self.inputs,&self.call.intrinsic(),&self.transfer,&self.forward,None).empty_beta)
    }

    /// The condition's relation and alias log laws in chain layout (`ChainCall::log_posteriors` of
    /// the condition under itself) from this pass's forward sweep and one differentiating backward
    /// sweep, whose β messages become `right`. The pass's evidence is its condition and it has slots.
    fn swept_posterior(&self)->&(Tensor<3>,[Tensor<4>;4]) {
        self.swept.get_or_init(||{
            assert!(self.own,"a posterior of a pass whose evidence is its condition");
            let banks=self.banks.as_ref().expect("a pass with slots");
            let (relation,aliases,right)=self.call.swept_log_posterior_laws(&self.condition,banks,&self.inputs,&self.transfer,&self.forward);
            let _=self.right.set(right);
            (relation,aliases)
        })
    }

    /// `ChainCall::canonical_field_marginals` of the condition under itself, from this pass's sweeps.
    pub fn canonical_marginals(&self,reference:&FieldReference)->Result<CanonicalFieldMarginals,String>{
        self.call.check_canonical(&self.condition,reference)?;
        self.call.canonical_marginals(&self.evidence_posterior(),reference)
    }

    /// Relation probabilities in head layout, including local EMPTY.
    pub fn relation_marginals(&self)->Tensor<3> {
        let call=&self.call;
        if call.dims().1==0 {
            return Tensor::zeros([call.rows,call.queries,call.potentials[RELATION].dims()[2]],&call.gates.device());
        }
        let log_relation=self.swept.get().map_or_else(||self.swept_token_laws().0.clone(),|(relation,_)|relation.clone());
        call.to_rows(log_relation).exp()
    }

    fn swept_token_laws(&self)->&(Tensor<3>,[Tensor<3>;4]) {
        self.swept_tokens.get_or_init(||{
            assert!(self.own,"a posterior of a pass whose evidence is its condition");
            if let Some((relation,aliases))=self.swept.get() {
                let tokens=aliases.each_ref().map(|aliases|{
                    let [documents,slots,tokens,_]=aliases.dims();
                    crate::chain_kernels::log_sum_dim(aliases.clone(),3).reshape([documents,slots,tokens])
                });
                return (relation.clone(),tokens);
            }
            let banks=self.banks.as_ref().expect("a pass with slots");
            let (relation,tokens,right)=self.call.swept_log_token_laws(&self.condition,banks,&self.inputs,&self.transfer,&self.forward);
            let _=self.right.set(right);
            (relation,tokens)
        })
    }

    /// Relation and endpoint token probabilities without expanding the byte posterior.
    pub fn token_marginals(&self)->FieldMarginals {
        let call=&self.call;
        let physical=call.physical_endpoint_width();
        let relation=self.relation_marginals();
        let device=relation.device();
        if call.dims().1==0 {
            return FieldMarginals {
                relation,endpoints:std::array::from_fn(|_|Tensor::zeros([call.rows,call.queries,physical+1],&device)),
                empty:Tensor::zeros([call.rows,call.queries],&device),log_evidence:self.forward.log_evidence.clone(),
            };
        }
        let inactive=relation.clone().narrow(2,call.no_relation,1);
        let endpoints=self.swept_token_laws().1.each_ref().map(|tokens| {
            let tokens=call.unpack_endpoint_rows(tokens.clone().unsqueeze_dim::<4>(3),f32::NEG_INFINITY)
                .reshape([call.rows,call.queries,physical]).exp();
            Tensor::cat(vec![tokens,inactive.clone()],2)
        });
        FieldMarginals{relation,endpoints,empty:inactive.reshape([call.rows,call.queries]),log_evidence:self.forward.log_evidence.clone()}
    }

    /// Physical-layout marginals of this condition, retaining the messages for held-value queries.
    pub fn evidence_posterior(&self)->EvidencePosterior {
        let call=&self.call;
        let (documents,slots,_)=call.dims();
        let (log_evidence,log_relation,log_aliases)=if slots==0 {
            let device=call.gates.device();
            let relation=Tensor::full([call.rows,call.queries,call.potentials[0].dims()[2]],f32::NEG_INFINITY,&device);
            let aliases=std::array::from_fn(|field|{
                let [_,_,_,bytes]=call.byte_dims(field);
                Tensor::full([call.rows,call.queries,call.physical_endpoint_width(),bytes],f32::NEG_INFINITY,&device)
            });
            (Tensor::zeros([documents],&device),relation,aliases)
        } else {
            let (relation,aliases)=self.swept_posterior().clone();
            let (relation,aliases)=call.in_rows(relation,aliases);
            (self.forward.log_evidence.clone(),relation,aliases)
        };
        EvidencePosterior{evidence:self.physical_condition.as_ref().unwrap_or(&self.condition).clone(),log_evidence,log_relation,log_aliases}
    }

    /// The inputs of `call` under `evidence` and this pass's condition, where `call` and
    /// `evidence` differ from this pass's only at `field`: the other fields' banks and leaves are
    /// this pass's.
    fn inputs_at(&self,call:&ChainCall,field:usize,evidence:&[ChainEvidence])->ChainInputs {
        let mut banks=self.banks.clone().expect("a pass with slots");
        banks[field]=call.bank(&self.condition,field);
        let reused=std::array::from_fn(|f|(f!=field).then_some(&self.inputs));
        call.inputs_with(evidence,&self.condition,&banks,Some(reused),#[cfg(test)] None)
    }

    /// Contract requested replacement slots against their saved prefix and suffix. For each
    /// variant, output document d's slot s at d·Q + s. Contract plain slots together and stack
    /// programmed slots, sizing each batch to the `GATED_ELEMENTS` workspace. Read these masses
    /// and the optional joint log evidence together.
    fn replacement_partitions(&self,forward:&Forward,right:&[(Tensor<2>,Tensor<1>)],
        variants:&[ChainInputs],slots:&[Vec<usize>],joint_evidence:Option<Tensor<1>>)->(Vec<f64>,Vec<Vec<f64>>){
        use crate::chain_kernels::{add_messages,log_total,positive_slot,weigh};
        let (d,q,states)=self.call.dims();
        let device=self.call.gates.device();
        let (plain,programs):(Vec<(usize,usize)>,Vec<(usize,usize)>)=slots.iter().enumerate()
            .flat_map(|(k,slots)|slots.iter().map(move |&s|(k,s)))
            .partition(|&(k,s)|variants[k].programs[s].is_none());
        // Every variant's rows `[K·D·Q, ·]`: variant k's document d at slot s is row (k·D + d)·Q + s.
        let flat=|pick:&dyn Fn(&ChainInputs)->Tensor<3>|{let parts=variants.iter().map(pick).collect::<Vec<_>>();
            let width=parts[0].dims()[2];Tensor::cat(parts,0).reshape([variants.len()*d*q,width])};
        let leaves:[Tensor<2>;CHAIN_FIELDS]=std::array::from_fn(|f|flat(&|inputs:&ChainInputs|inputs.leaves[f].clone()));
        let empty=flat(&|inputs:&ChainInputs|inputs.empty.clone());
        let groups=self.transfer.groups;
        let gate_edges=self.inputs.gates.dims()[2];
        // The variants change a field's evidence or held law, never its gates.
        let gates=self.inputs.gates.clone().reshape([d*q,gate_edges,groups,groups]);
        // This pass's messages `[Q·D, ·]`: document d at slot s is row s·D + d.
        let messages=|list:&[(Tensor<2>,Tensor<1>)]|(Tensor::cat(list.iter().map(|m|m.0.clone()).collect(),0),
            Tensor::cat(list.iter().map(|m|m.1.clone()).collect(),0));
        let (entries,after)=(messages(&forward.relation_entry),messages(right));
        let per_row=groups*states+query_edge_elements(&self.transfer,gate_edges,states,false);
        let per_pass=(GATED_ELEMENTS/(d*per_row).max(1)).max(1);
        let chunks=plain.chunks(per_pass).map(|chunk|(chunk,false)).chain(programs.chunks(per_pass).map(|chunk|(chunk,true)));
        let mut masses=chunks.map(|(chunk,program)|{
            let n=chunk.len();
            let _column=dre_core::profile::columns(if program {dre_core::profile::Column::QueryProgram} else {dre_core::profile::Column::QueryPlain},n);
            let rows=int(chunk.iter().flat_map(|&(k,s)|(0..d).map(move |document|((k*d+document)*q+s) as i32)).collect(),[n*d],&device);
            let at=int(chunk.iter().flat_map(|&(_,s)|(0..d).map(move |document|(s*d+document) as i32)).collect(),[n*d],&device);
            let gate_rows=int(chunk.iter().flat_map(|&(_,s)|(0..d).map(move |document|(document*q+s) as i32)).collect(),[n*d],&device);
            let gates=gates.clone().select(0,gate_rows);
            let gated=self.transfer.within_slot(gates);
            let entry=(entries.0.clone().select(0,at.clone()),entries.1.clone().select(0,at.clone()));
            let stack=program.then(||SlotProgram::stacked(&chunk.iter()
                .map(|&(k,s)|variants[k].programs[s].as_ref().expect("a program slot")).collect::<Vec<_>>(),d));
            let positive=positive_slot(stack.as_ref(),entry.clone(),&gated,
                |field|leaves[field].clone().select(0,rows.clone()));
            let (x,scale)=add_messages(positive,weigh(entry.0,entry.1,empty.clone().select(0,rows)));
            let (b,bs)=(after.0.clone().select(0,at.clone()),after.1.clone().select(0,at));
            log_total(x+b)+scale+bs
        }).collect::<Vec<_>>();
        let joint_rows=joint_evidence.as_ref().map_or(0,|mass|mass.dims()[0]);
        masses.extend(joint_evidence);
        let mut masses=host(Tensor::cat(masses,0));
        let joint=masses.split_off(masses.len()-joint_rows);
        let mut partitions=vec![vec![f64::NAN;d*q];variants.len()];
        for (&(variant,slot),documents) in plain.iter().chain(&programs).zip(masses.chunks_exact(d)) {
            for (document,&mass) in documents.iter().enumerate() {
                partitions[variant][document*q+slot]=mass;
            }
        }
        (joint,partitions)
    }

    fn proposal_event(&self, d:usize, s:usize, field:usize, sample:&DocumentSample)->FieldEvidence {
        let call=&self.call;
        let token=sample.facts[s][field];
        if field==RELATION {return FieldEvidence::Values(vec![token]);}
        if token==call.physical_endpoint_width() {
            return FieldEvidence::Values(vec![call.potentials[field].dims()[2]]);
        }
        let point=sample.endpoints[s][field-1];
        if let Some(source)=&call.query_source {
            let doc=&call.documents[d];
            if let Some(metadata)=source.tokens[doc.row].get(point.token).and_then(Option::as_ref) {
                let raw=metadata.start+point.byte_offset;
                let aliases=self.proposal_aliases.get_or_init(|| {
                    assert!(call.endpoint_order.is_some(),"proposal aliases need source document ranges");
                    call.counts.iter().enumerate().map(|(d,&slots)| {
                        if slots==0 {return Vec::new();}
                        let mut aliases=call.endpoint_coordinates(d).into_iter().map(|(point,raw)|(raw,point)).collect::<Vec<_>>();
                        aliases.sort_unstable();
                        aliases.dedup();
                        aliases
                    }).collect()
                });
                let aliases=&aliases[d];
                let first=aliases.partition_point(|&(boundary,_)|boundary<raw);
                return FieldEvidence::EndpointValues(aliases[first..].iter().take_while(|(boundary,_)|*boundary==raw)
                    .map(|&(_,point)|point).collect());
            }
        }
        FieldEvidence::EndpointValues(call.endpoint_layout.as_ref().map_or(Some(point),|layout|layout.point(d,point)).into_iter().collect())
    }

    fn scored_proposal(&self,sample:&ChainSample,requested:&[Vec<FieldRef>])->Ref<'_,ScoredProposal> {
        {
            let mut cached=self.scored.borrow_mut();
            if cached.as_ref().is_none_or(|scored|scored.sample!=*sample) {
                assert_eq!(sample.documents.len(),self.call.counts.len());
                let fields=self.call.counts.iter().map(|&slots|
                    (0..slots).map(|_|std::array::from_fn(|_|None)).collect()).collect();
                *cached=Some(ScoredProposal{sample:sample.clone(),fields});
            }
            let scored=cached.as_mut().expect("a proposal to score");
            let mut missing=Vec::new();
            for (document,fields) in requested.iter().enumerate() {
                for &at in fields {
                    if scored.fields[document][at.slot][at.field].is_none() {
                        missing.push((document,at));
                    }
                }
            }
            missing.sort_unstable();
            missing.dedup();
            let events=missing.iter().map(|&(d,at)|self.proposal_event(d,at.slot,at.field,&sample.documents[d]))
                .collect::<Vec<_>>();
            let scores=self.score_proposal_events(&missing,&events);
            for (((d,at),evidence),log_probability) in missing.into_iter().zip(events).zip(scores) {
                scored.fields[d][at.slot][at.field]=Some(ProposalEvent{evidence,log_probability});
            }
        }
        Ref::map(self.scored.borrow(),|scored|scored.as_ref().expect("a scored proposal"))
    }

    /// Gather only the selected aliases and reduce their log masses on the device.
    fn score_proposal_events(&self,fields:&[(usize,FieldRef)],events:&[FieldEvidence])->Vec<f64> {
        if events.is_empty() {return Vec::new();}
        use crate::chain_kernels::{finite_shift,safe_log};
        let (relation,aliases)=self.swept_posterior();
        let device=relation.device();
        let mut positions:[Vec<i32>;CHAIN_FIELDS]=Default::default();
        let mut destinations:[Vec<i32>;CHAIN_FIELDS]=Default::default();
        for (index,(&(d,FieldRef{slot,field}),event)) in fields.iter().zip(events).enumerate() {
            match event {
                FieldEvidence::Values(values)=>{
                    let value=if field==RELATION {values[0]}else{self.call.no_relation};
                    positions[RELATION].extend([d as i32,slot as i32,value as i32]);
                    destinations[RELATION].push(index as i32);
                }
                FieldEvidence::EndpointValues(points)=>{
                    for point in points {
                        positions[field].extend([d as i32,slot as i32,point.token as i32,point.byte_offset as i32]);
                        destinations[field].push(index as i32);
                    }
                }
                FieldEvidence::Hidden=>unreachable!("a proposal has a value"),
            }
        }
        let count=events.len();
        let mut gathered=Vec::<Tensor<1>>::new();
        let mut owners=Vec::new();
        for (field,(positions,destinations)) in positions.into_iter().zip(destinations).enumerate() {
            if destinations.is_empty() {continue;}
            let entries=destinations.len();
            let values=if field==RELATION {
                relation.clone().gather_nd(int(positions,[entries,3],&device))
            } else {
                aliases[field-1].clone().gather_nd(int(positions,[entries,4],&device))
            };
            gathered.push(values);
            owners.extend(destinations);
        }
        let entries=owners.len();
        if entries==0 {return vec![f64::NEG_INFINITY;count];}
        let owners=int(owners,[entries],&device);
        let values=Tensor::cat(gathered,0);
        let top=finite_shift(Tensor::<1>::full([count],f32::NEG_INFINITY,(&device,values.dtype()))
            .select_assign(0,owners.clone(),values.clone(),IndexingUpdateOp::Max));
        let mass=(values-top.clone().select(0,owners.clone())).exp();
        let sums=Tensor::<1>::zeros([count],(&device,top.dtype())).select_assign(0,owners,mass,IndexingUpdateOp::Add);
        host(safe_log(sums)+top)
    }

    /// The held-row conditional law at each requested row and field (`at[d][s][f]`) of the
    /// condition, per field with requested rows. Remove precisely one observation; keep
    /// paired-mention and tuple constraints in the posterior.
    pub fn left_out_canonical_marginals(&self,at:&[Vec<[bool;CHAIN_FIELDS]>],held:&HeldRows,reference:&FieldReference)
        ->Result<Vec<(usize,CanonicalFieldMarginals)>,String>{
        let laws=self.left_out_laws(at,held,ChainCall::HELD_ROW_ELEMENTS)?;
        laws.into_iter().map(|(field,relation,aliases)|Ok((field,self.call.project_canonical(relation,aliases,reference)?))).collect()
    }

    /// Log masses of the held value and strongest different canonical value, in chain
    /// document/slot/field order. A requested endpoint index is a canonical raw boundary, NONE
    /// or inactive in the physical reference. Sum all aliases of one boundary before ranking.
    /// Unrequested fields have no answer. Impossible individual values keep negative infinity.
    pub(crate) fn held_value_and_runner_up_log_masses(&self,
        selected:&[Vec<[Option<usize>;CHAIN_FIELDS]>],held:&HeldRows,reference:&FieldReference)
        ->Result<HeldMarginLogMasses,String>{
        let base=&self.call;
        base.check_canonical(&self.condition,reference)?;
        if selected.len()!=base.counts.len()||selected.iter().zip(&base.counts).any(|(a,&n)|a.len()!=n) {
            return Err("invalid held margin row selection".into());
        }
        let at=selected.iter().map(|doc|doc.iter().map(|fields|fields.map(|value|value.is_some())).collect::<Vec<_>>()).collect::<Vec<_>>();
        let mut result=base.counts.iter().map(|&slots|vec![[None;CHAIN_FIELDS];slots]).collect::<Vec<_>>();
        if !at.iter().flatten().any(|flags|flags.iter().any(|&selected|selected)) {return Ok(result);}
        // Account for the four picked byte laws, their posterior laws, and concurrent values
        // in normalization and alias reduction. Retain only the three scalars for each answer.
        let alias_bytes=(0..4).map(|field|base.byte_dims(field)[2..].iter().product::<usize>()
            *std::mem::size_of::<f32>()).sum::<usize>();
        let alias_rows=held_margin_rows(alias_bytes)?;
        let group_rows=self.left_out_group_rows(ChainCall::HELD_ROW_ELEMENTS).min(alias_rows);
        let mut summaries=Vec::new();
        let mut owners=Vec::new();
        self.visit_left_out_chunks(&at,held,group_rows,|field,d,slots,z,relation,aliases|{
            let count=relation.dims()[0];
            let device=relation.device();
            let law=if field==RELATION {
                drop(aliases);
                relation.reshape([count,base.potentials[RELATION].dims()[2]])
            } else {
                let alias=aliases.into_iter().nth(field-1).expect("one law for each endpoint");
                let [_,_,tokens,classes]=alias.dims();
                let document=&base.documents[d];
                let canonicals=reference.document_aliases(document.row,document.source_document);
                let canonical_width=canonicals.len();
                let mut addresses=Vec::new();
                let mut canonical_indices=Vec::new();
                for (canonical,points) in canonicals.iter().enumerate() {
                    for &point in points {
                        let point=match &base.endpoint_layout {Some(layout)=>layout.point(d,point),None=>Some(point)};
                        let Some(point)=point else {continue;};
                        if point.token>=tokens||point.byte_offset>=classes {return Err("held alias outside byte law".into());}
                        addresses.push((point.token*classes+point.byte_offset) as i32);
                        canonical_indices.push(canonical as i32);
                    }
                }
                let entries=addresses.len();
                let values=alias.reshape([count,tokens*classes]).select(1,int(addresses,[entries],&device));
                let indices=int(canonical_indices,[entries],&device);
                // Identical log-domain reduction to FieldReference::canonical_log_mass.
                let top=crate::chain_kernels::finite_shift(Tensor::<2>::full([count,canonical_width],f32::NEG_INFINITY,&device)
                    .select_assign(1,indices.clone(),values.clone(),IndexingUpdateOp::Max));
                let shares=(values-top.clone().select(1,indices.clone())).exp();
                let canonical=crate::chain_kernels::safe_log(Tensor::<2>::zeros([count,canonical_width],&device)
                    .select_assign(1,indices,shares,IndexingUpdateOp::Add))+top;
                let inactive=relation.slice([0..count,0..1,base.no_relation..base.no_relation+1]).reshape([count,1]);
                canonical.slice_assign([0..count,canonical_width-1..canonical_width],inactive)
            };
            let width=law.dims()[1];
            let mut values=Vec::with_capacity(count);
            for &slot in slots {
                let index=selected[d][slot][field].expect("selected held margin");
                if index>=width {return Err("held value is outside the canonical replacement law".into());}
                values.push(index as i32);
            }
            values.resize(count,*values.last().expect("nonempty query chunk"));
            let index=int(values,[count,1],&device);
            let held=law.clone().gather(1,index.clone());
            let alternatives=law.scatter(1,index,Tensor::full([count,1],f32::NEG_INFINITY,&device),IndexingUpdateOp::Assign)
                .max_dim(1);
            summaries.push(Tensor::cat(vec![z.reshape([count,1]),held,alternatives],1).narrow(0,0,slots.len()));
            owners.extend(slots.iter().map(|&slot|(d,slot,field)));
            // Dispatch the chunk before recording another so fusion can reclaim its byte
            // buffers. The device can keep running while the host prepares the next chunk.
            device.flush().map_err(|error|format!("held margin dispatch: {error}"))?;
            Ok(())
        })?;
        let rows=host(Tensor::cat(summaries,0));
        for ((d,slot,field),values) in owners.into_iter().zip(rows.chunks_exact(3)) {
            if !values[0].is_finite(){return Err("held evidence has zero mass".into());}
            result[d][slot][field]=Some((values[1] as f32,values[2] as f32));
        }
        Ok(result)
    }

    fn left_out_group_rows(&self,group_elements:usize)->usize {
        let base=&self.call;
        let (_,_,states)=base.dims();
        let byte_per_row=(0..4).map(|field|base.byte_dims(field)[2..].iter().product::<usize>()).sum::<usize>();
        let tables=base.tables.iter().map(|t|t.dims()[1..].iter().product::<usize>()).sum::<usize>();
        let available=group_elements.saturating_sub(tables);
        let edge_elements=query_edge_elements(&self.transfer,base.gates.dims()[2],states,true);
        let gated_row=self.transfer.groups*states;
        (available/(byte_per_row+edge_elements).max(1)).min(GATED_ELEMENTS/gated_row.max(1)).max(1)
    }

    fn visit_left_out_chunks(&self,at:&[Vec<[bool;CHAIN_FIELDS]>],held:&HeldRows,largest:usize,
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
        self.visit_left_out_chunks(at,held,self.left_out_group_rows(group_elements),|field,d,group,z,p,a|{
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

/// Inverse CDF of unnormalised log weights; the last positive class absorbs roundoff.
fn categorical(log_weights: &[f64], uniform: f64) -> usize {
    categorical_by(log_weights.len(),|i|log_weights[i],uniform)
}

fn categorical_by(count:usize,weight:impl Fn(usize)->f64,uniform:f64)->usize{
    let total=sum_log_weights((0..count).map(&weight));
    assert!(total.is_finite(), "a draw from an impossible event");
    let mut cumulative = 0.0;
    let mut last = 0;
    for index in 0..count {
        let weight=weight(index);
        if weight == f64::NEG_INFINITY { continue; }
        last = index;
        cumulative += (weight - total).exp();
        if uniform < cumulative { return index; }
    }
    last
}

impl ChainUniforms {
    /// Values one document's draw consumes: the count, then a state and a value per position.
    pub fn per_document(slots: usize) -> usize { 1 + 24 * slots }

    pub fn from_seed(seed: u64, documents: &[ChainDocument]) -> Self {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(seed);
        Self { documents: documents.iter().map(|document|
            (0..Self::per_document(document.slots.len())).map(|_| rng.random::<f64>()).collect()).collect() }
    }
}

impl ChainCall {
    pub fn condition_pass(&self,condition:&[ChainEvidence])->ConditionPass {
        let compact=self.compact_evidence(condition);
        let call=self.without_autodiff().conditioned_bytes(&compact);
        let mut pass=ConditionPass::new(call,&compact,&compact);
        if matches!(&compact,std::borrow::Cow::Owned(_)) {pass.physical_condition=Some(condition.to_vec());}
        pass
    }

    /// Queries of `condition` with one slot of document `document` under its own evidence and
    /// condition instead (the document's excluded tuples and supplied mentions stay): per
    /// `log_evidence` query the chain's log Z, per `laws` query that slot's relation law.
    ///
    /// Every other slot is the condition's, so the messages entering the query slot (after its
    /// transfer) and leaving it are those of one sweep of `condition`, and each query is its slot
    /// alone between them. The log evidence queries are the slots of one document whose slots pass
    /// no message to one another, a power of two of them per pass (the last repeated, its result
    /// unread) within `HELD_ROW_ELEMENTS` byte-law elements and `GATED_ELEMENTS` gated partial
    /// products: the plain slots by the plain chain, the program slots as one stacked program. Each
    /// one's mass inside its slot is added to the scales of its messages in f64, so queries at one
    /// slot differ by their slot masses alone. The law queries are one-slot documents between those
    /// messages (`left_out_laws`), a power of two of them per pass within the same limits and
    /// one shared set of document tables. One host read.
    pub fn slot_queries(&self,condition:&[ChainEvidence],document:usize,log_evidence:&[SlotQuery],laws:&[SlotQuery])->SlotAnswers {
        let pass=self.condition_pass(condition);
        self.slot_queries_on_pass(&pass,document,log_evidence,laws,None)
    }

    /// Score exact paired-endpoint unions and relation reveals using one already
    /// conditioned pass. The original slot's legal support remains part of each
    /// event; the other slots keep their forward and backward messages.
    pub fn role_slot_queries(&self,pass:&ConditionPass,document:usize,targets:&[SlotRoleQuery],laws:&[SlotQuery])->SlotAnswers {
        let own=&pass.physical_condition.as_ref().unwrap_or(&pass.condition)[document];
        let mut queries=Vec::with_capacity(targets.len());
        let mut pairs=Vec::with_capacity(targets.len());
        for target in targets {
            assert_ne!(target.relation,self.no_relation,"a role query is a positive event");
            let condition=own.fields[target.slot].clone();
            let mut evidence=condition.clone();
            let relation_allowed=match &condition[RELATION] {
                FieldEvidence::Hidden=>true,
                FieldEvidence::Values(values)=>values.contains(&target.relation),
                FieldEvidence::EndpointValues(_)=>false,
            };
            evidence[RELATION]=FieldEvidence::Values(if relation_allowed {vec![target.relation]}else{Vec::new()});
            let pairs_at_slot=std::array::from_fn(|role| {
                let first=2*role+1;
                let allowed=|field,point:&PointerEndpoint|match &condition[field] {
                    FieldEvidence::Hidden=>true,
                    FieldEvidence::Values(tokens)=>tokens.contains(&point.token),
                    FieldEvidence::EndpointValues(points)=>points.contains(point),
                };
                let mut valid=target.pairs[role].iter().copied().filter(|pair|
                    allowed(first,&pair[0])&&allowed(first+1,&pair[1])
                    &&own.endpoint_pairs(target.slot,role).is_none_or(|pairs|pairs.contains(pair))
                    &&own.supplied_endpoint_mentions.as_ref().is_none_or(|pairs|pairs.contains(pair)))
                    .collect::<Vec<_>>();
                valid.sort_unstable();
                valid.dedup();
                let (mut starts,mut ends):(Vec<_>,Vec<_>)=valid.iter().map(|&[start,end]|(start,end)).unzip();
                starts.dedup();
                ends.sort_unstable();
                ends.dedup();
                if !valid.is_empty()&&starts.len().saturating_mul(ends.len())==valid.len() {
                    evidence[first]=FieldEvidence::EndpointValues(starts);
                    evidence[first+1]=FieldEvidence::EndpointValues(ends);
                    None
                }else{Some(valid)}
            });
            queries.push(SlotQuery{slot:target.slot,evidence,condition});
            pairs.push(pairs_at_slot);
        }
        self.slot_queries_on_pass(pass,document,&queries,laws,Some(&pairs))
    }

    fn slot_queries_on_pass(&self,pass:&ConditionPass,document:usize,log_evidence:&[SlotQuery],laws:&[SlotQuery],
        target_pairs:Option<&[[Option<Vec<[PointerEndpoint;2]>>;2]]>)->SlotAnswers {
        use crate::chain_kernels::{add_messages,log_total,positive_slot,weigh};
        let plain_call=self.without_autodiff();
        let log_condition=host(pass.forward.log_evidence.clone());
        if log_evidence.is_empty()&&laws.is_empty() {return SlotAnswers{log_condition,log_evidence:Vec::new(),relation:Vec::new()};}
        assert!(log_evidence.iter().chain(laws).all(|query|query.slot<plain_call.counts[document]),"a query slot outside its document");
        let compact_fields=|fields:&[FieldEvidence;CHAIN_FIELDS]|plain_call.endpoint_layout.as_ref().filter(|layout|!layout.shares_physical_axis())
            .map_or_else(||fields.clone(),|layout|layout.fields(document,fields));
        let compact_queries=|queries:&[SlotQuery]|queries.iter().map(|q|SlotQuery{slot:q.slot,
            evidence:compact_fields(&q.evidence),condition:compact_fields(&q.condition)}).collect::<Vec<_>>();
        let queries=compact_queries(log_evidence);
        let laws=compact_queries(laws);
        let (documents,_,states)=plain_call.dims();
        let labels=plain_call.potentials[RELATION].dims()[2];
        let device=plain_call.gates.device();
        let right=pass.right();
        // The pass's messages `[Q·D, ·]`: document d at slot s is row s·D + d.
        let messages=|list:&[(Tensor<2>,Tensor<1>)]|(Tensor::cat(list.iter().map(|m|m.0.clone()).collect(),0),
            Tensor::cat(list.iter().map(|m|m.1.clone()).collect(),0));
        let (entries,after)=(messages(&pass.forward.relation_entry),messages(right));
        let groups=pass.transfer.groups;
        let gate_edges=plain_call.gates.dims()[2];
        let bytes=(0..4).map(|field|plain_call.byte_dims(field)[2..].iter().product::<usize>()).sum::<usize>();
        let tables=plain_call.tables.iter().map(|t|t.dims()[1..].iter().product::<usize>()).sum::<usize>();
        let available=Self::HELD_ROW_ELEMENTS.saturating_sub(tables);
        let per_row=bytes+query_edge_elements(&pass.transfer,gate_edges,states,!laws.is_empty());
        let gated_row=groups*states;
        let size=1<<(available/per_row.max(1)).min(GATED_ELEMENTS/gated_row.max(1)).max(1).ilog2();
        let own=&pass.condition[document];
        let one=|fields:Vec<[FieldEvidence;CHAIN_FIELDS]>,at:&[usize]|picked_evidence(own,fields,at);
        // Per contraction, each row's query (None for a repeat) and the rows' slot masses and message scales.
        let (mut order,mut parts)=(Vec::new(),Vec::new());
        for (chunk,start) in queries.chunks(size).zip((0..).step_by(size)) {
            let n=chunk.len().next_power_of_two();
            let padded=chunk.iter().chain(std::iter::repeat_n(chunk.last().expect("chunks are nonempty"),n-chunk.len())).collect::<Vec<_>>();
            let at=padded.iter().map(|query|query.slot).collect::<Vec<_>>();
            let condition=[one(padded.iter().map(|query|query.condition.clone()).collect(),&at)];
            let mut evidence=[one(padded.iter().map(|query|query.evidence.clone()).collect(),&at)];
            if let Some(target_pairs)=target_pairs {
                let compact_point=|point|plain_call.endpoint_layout.as_ref().map_or(Some(point),|layout|layout.point(document,point));
                for i in 0..n {
                    for (role,pairs) in target_pairs[start+i.min(chunk.len()-1)].iter().enumerate() {
                        if let Some(pairs)=pairs {
                            let pairs=pairs.iter().filter_map(|&[a,b]|Some([compact_point(a)?,compact_point(b)?])).collect();
                            evidence[0].set_slot_endpoint_pairs(i,role,pairs);
                        }
                    }
                }
            }
            let call=if target_pairs.is_some() {
                pass.call.picked_slots(document,&[at.clone()],None)
            }else{
                plain_call.picked_slots(document,&[at.clone()],None).conditioned_bytes(&condition)
            };
            let inputs=call.inputs(&evidence,&condition);
            let gates=inputs.gates.clone().reshape([n,gate_edges,groups,groups]);
            let empty=inputs.empty.clone().reshape([n,states]);
            let (plain,programs):(Vec<usize>,Vec<usize>)=(0..n).partition(|&row|inputs.programs[row].is_none());
            for (rows,program) in [(plain,false),(programs,true)] {
                if rows.is_empty() {continue;}
                let m=rows.len();
                let index=int(rows.iter().map(|&row|row as i32).collect(),[m],&device);
                let message=int(rows.iter().map(|&row|(at[row]*documents+document) as i32).collect(),[m],&device);
                let gates=gates.clone().select(0,index.clone());
                let gated=pass.transfer.within_slot(gates);
                let entry=(entries.0.clone().select(0,message.clone()),Tensor::<1>::zeros([m],&device));
                let stack=program.then(||SlotProgram::stacked(&rows.iter()
                    .map(|&row|inputs.programs[row].as_ref().expect("a program slot")).collect::<Vec<_>>(),1));
                let positive=positive_slot(stack.as_ref(),entry.clone(),&gated,
                    |field|inputs.leaves[field].clone().reshape([n,states]).select(0,index.clone()));
                let (x,scale)=add_messages(positive,weigh(entry.0,entry.1,empty.clone().select(0,index)));
                let b=after.0.clone().select(0,message.clone());
                parts.extend([log_total(x+b)+scale,entries.1.clone().select(0,message.clone()),after.1.clone().select(0,message)]);
                order.push(rows.iter().map(|&row|(row<chunk.len()).then_some(start+row)).collect::<Vec<_>>());
            }
        }
        for chunk in laws.chunks(size) {
            let n=chunk.len().next_power_of_two();
            let padded=chunk.iter().chain(std::iter::repeat_n(chunk.last().expect("chunks are nonempty"),n-chunk.len())).collect::<Vec<_>>();
            let call=plain_call.picked_slots(document,&padded.iter().map(|query|vec![query.slot]).collect::<Vec<_>>(),None);
            let alone=|pick:&dyn Fn(&SlotQuery)->[FieldEvidence;CHAIN_FIELDS]|padded.iter().map(|query|one(vec![pick(query)],&[query.slot])).collect::<Vec<_>>();
            let (evidence,conditions)=(alone(&|query|query.evidence.clone()),alone(&|query|query.condition.clone()));
            let at=int(padded.iter().map(|query|(query.slot*documents+document) as i32).collect(),[n],&device);
            let boundary=Boundary{start:(entries.0.clone().select(0,at.clone()),entries.1.clone().select(0,at.clone())),
                end:(after.0.clone().select(0,at.clone()),after.1.clone().select(0,at))};
            let relation=call.log_relation_between(&evidence,&conditions,Some(boundary),Some(&pass.transfer));
            parts.push(relation.reshape([n*labels]).slice([0..chunk.len()*labels]));
        }
        let values=host(Tensor::cat(parts,0));
        let mut result=vec![0.0;queries.len()];
        let mut offset=0;
        for rows in order {
            let m=rows.len();
            for (k,query) in rows.into_iter().enumerate() {
                if let Some(query)=query {result[query]=values[offset+k]+values[offset+m+k]+values[offset+2*m+k];}
            }
            offset+=3*m;
        }
        SlotAnswers{log_condition,log_evidence:result,relation:values[offset..].chunks(labels).map(|law|law.iter().map(|v|v.exp()).collect()).collect()}
    }

    /// Chain-layout relation and alias log laws `[Dd,Qm,·]` in head layout `[rows,queries,·]`.
    fn in_rows(&self,relation:Tensor<3>,aliases:[Tensor<4>;4])->(Tensor<3>,[Tensor<4>;4]){
        (self.to_rows(relation),aliases.map(|p|self.unpack_endpoint_rows(p,f32::NEG_INFINITY)))
    }

    pub fn marginals(&self,condition:&[ChainEvidence])->FieldMarginals {
        self.field_marginals(&self.evidence_posterior(condition))
    }

    /// The posterior of one evidence list under itself, on the plain device: one forward and
    /// backward sweep that both `field_marginals` and `canonical_marginals` read.
    pub fn evidence_posterior(&self,evidence:&[ChainEvidence])->EvidencePosterior {
        self.condition_pass(evidence).evidence_posterior()
    }

    pub fn field_marginals(&self,posterior:&EvidencePosterior)->FieldMarginals {
        let relation=posterior.relation_probabilities();
        let log_evidence=posterior.log_evidence.clone();
        let log_aliases=posterior.log_aliases.clone();
        if self.queries==0 {
            let device=relation.device();
            return FieldMarginals {relation,endpoints:log_aliases.map(|p|Tensor::zeros([self.rows,0,p.dims()[2]+1],&device)),
                empty:Tensor::zeros([self.rows,0],&device),log_evidence};
        }
        let empty=relation.clone().slice([0..self.rows,0..self.queries,self.no_relation..self.no_relation+1]);
        let endpoints=log_aliases.map(|p| {let [r,q,t,_]=p.dims();
            Tensor::cat(vec![p.exp().sum_dim(3).reshape([r,q,t]),empty.clone()],2)});
        FieldMarginals {relation,endpoints,empty:empty.reshape([self.rows,self.queries]),log_evidence}
    }

    /// The four complete endpoint log laws (raw boundaries, positive NONE, inactive).
    pub fn canonical_endpoint_marginals(&self,evidence:&[ChainEvidence],reference:&FieldReference)
        ->Result<[Tensor<3>;4],String>{
        Ok(self.canonical_field_marginals(evidence,reference)?.log_endpoints)
    }

    pub fn canonical_field_marginals(&self,evidence:&[ChainEvidence],reference:&FieldReference)
        ->Result<CanonicalFieldMarginals,String>{
        self.check_canonical(evidence,reference)?;
        self.canonical_marginals(&self.evidence_posterior(evidence),reference)
    }

    /// The canonical laws of an evidence posterior of this call.
    pub fn canonical_marginals(&self,posterior:&EvidencePosterior,reference:&FieldReference)
        ->Result<CanonicalFieldMarginals,String>{
        self.check_canonical(&posterior.evidence,reference)?;
        if host(posterior.log_evidence.clone()).iter().any(|mass|!mass.is_finite()){return Err("no normalized posterior for impossible evidence".into());}
        self.project_canonical(posterior.log_relation.clone(),posterior.log_aliases.clone(),reference)
    }

    fn check_canonical(&self,evidence:&[ChainEvidence],reference:&FieldReference)->Result<(),String>{
        if evidence.len()!=self.documents.len()||evidence.iter().zip(&self.counts).any(|(e,&q)|e.fields.len()!=q){
            return Err("canonical marginal evidence differs from the call's slots".into());
        }
        for doc in &self.documents {for &slot in &doc.slots {
            if reference.owner_document(doc.row*self.queries+slot)!=Some((doc.row,doc.source_document)){
                return Err("canonical reference identifies a different source document".into());
            }
        }}
        Ok(())
    }

    /// Canonical log laws of relation and alias log laws: each boundary's aliases summed in log space.
    fn project_canonical(&self,log_relation:Tensor<3>,log_aliases:[Tensor<4>;4],reference:&FieldReference)
        ->Result<CanonicalFieldMarginals,String>{
        let inactive=if self.queries==0 {Tensor::full([self.rows,0,1],f32::NEG_INFINITY,&log_relation.device())}else{
            log_relation.clone().slice([0..self.rows,0..self.queries,self.no_relation..self.no_relation+1])
        };
        let [a,b,c,d]=log_aliases.each_ref().map(|p|reference.canonical_log_mass(p.clone(),inactive.clone()));
        Ok(CanonicalFieldMarginals {log_relation,log_aliases,log_endpoints:[a?,b?,c?,d?]})
    }

    /// `[Dd,Qm,X]` log masses per chain document back to the head's `[rows,queries,X]`; slots of
    /// no document stay −∞.
    fn to_rows(&self, values: Tensor<3>) -> Tensor<3> {
        self.to_rows_with_fill(values,f32::NEG_INFINITY)
    }

    pub(crate) fn to_rows_with_fill(&self, values: Tensor<3>, fill: f32) -> Tensor<3> {
        let (documents, slots, _) = self.dims();
        let classes = values.dims()[2];
        let device = values.device();
        // One chain per physical row with prefix slot IDs already has the desired row layout.
        // Preserve the fill at unused slots without gathering and writing every live value.
        let physical_prefixes = documents == self.rows && slots == self.queries
            && self.documents.iter().enumerate().all(|(row, document)| {
                document.row == row && document.slots.iter().copied().eq(0..document.slots.len())
            });
        if physical_prefixes {
            if self.counts.iter().all(|&count| count == slots) {
                return values;
            }
            let padded = self.padded();
            let padded = if device.is_autodiff() { padded.autodiff() } else { padded.inner() };
            return values.mask_fill(padded, fill);
        }
        let (mut source, mut target) = (Vec::new(), Vec::new());
        for (index, document) in self.documents.iter().enumerate() {
            for (k, &slot) in document.slots.iter().enumerate() {
                source.push((index * slots + k) as i32);
                target.push((document.row * self.queries + slot) as i32);
            }
        }
        let count = source.len();
        let picked = values.reshape([documents * slots, classes]).select(0, int(source, [count], &device));
        Tensor::<2>::full([self.rows * self.queries, classes], fill, &device)
            .select_assign(0, int(target, [count], &device), picked, IndexingUpdateOp::Assign)
            .reshape([self.rows, self.queries, classes])
    }

    fn held_field(&self,held:&HeldRows,field:usize)->Self {
        let mut call=self.clone();
        if field==RELATION {
            call.potentials[field]=self.to_chain(held.relation.clone().inner())/f64::from(self.temperature);
            return call;
        }
        let f=field-1;
        let mut potential=self.pack_endpoint_rows(held.endpoints[f].clone().inner(),f32::NEG_INFINITY)/f64::from(self.temperature);
        if let Some(sums)=call.byte_sums.as_mut(){
            sums[f]=self.pack_endpoint_rows(held.byte_sums.as_ref().expect("tempered held law requires byte sums")[f].clone().inner(),0.0);
            potential=potential+sums[f].clone();
        }
        call.potentials[field]=potential;
        if let Some(laws)=call.query_source.as_mut().and_then(|source|source.laws.as_mut()) {
            let query=self.to_chain(held.byte_queries[f].clone().inner());
            laws[f].query=query;
            laws[f].tilt=None;
        }else{
            assert_eq!(self.byte_dims(f)[3],1,"held byte queries need source metadata");
        }
        call
    }

    /// One source document's listed slot sets as independent chain rows.
    /// A shared table stays at batch width one. A held query reads only the
    /// changed field's potential and byte data from the held call.
    fn picked_slots(&self,document:usize,lists:&[Vec<usize>],held:Option<(&HeldRows,usize)>)->Self {
        let device=self.gates.device();
        let (_,slots,_)=self.dims();
        let n=lists.len();
        let width=lists.iter().map(Vec::len).max().unwrap_or(0);
        let flat=int(lists.iter().flat_map(|list|(0..width).map(move |k|(document*slots+list[k.min(list.len()-1)]) as i32))
            .collect(),[n*width],&device);
        let pick3=|t:&Tensor<3>|{let [d,q,v]=t.dims();t.clone().reshape([d*q,v]).select(0,flat.clone()).reshape([n,width,v])};
        let pick4=|t:&Tensor<4>|{let [d,q,a,b]=t.dims();t.clone().reshape([d*q,a,b]).select(0,flat.clone()).reshape([n,width,a,b])};
        let pick5=|t:&Tensor<5>|{let [d,q,e,a,b]=t.dims();t.clone().reshape([d*q,e,a,b]).select(0,flat.clone()).reshape([n,width,e,a,b])};
        // Select the saved query from physical owners. It stays factored with
        // the document's source and legal offsets throughout the query.
        let replacement=held.map(|(saved,field)| {
            let doc=&self.documents[document];
            let physical_owners=int(lists.iter().flat_map(|list|(0..width).map(move |k|
                (doc.row*self.queries+doc.slots[list[k.min(list.len()-1)]]) as i32))
                .collect(),[n*width],&device);
            let selected=|values:&Tensor<3>|{
                let [b,q,v]=values.dims();
                values.clone().inner().reshape([b*q,v]).select(0,physical_owners.clone()).reshape([n,width,v])
            };
            if field==RELATION {
                return (field,selected(&saved.relation)/f64::from(self.temperature),None,None);
            }
            let endpoint=field-1;
            let compact=|values:Tensor<3>,fill:f32|{
                let Some(layout)=self.endpoint_layout.as_ref().filter(|layout|!layout.shares_physical_axis()) else {
                    return values;
                };
                let mut tokens=vec![(layout.physical-1) as i32;layout.width];
                let mut padding=vec![true;layout.width];
                for token in 0..layout.physical {
                    if let Some(point)=layout.point(document,PointerEndpoint{token,byte_offset:0}) {
                        tokens[point.token]=token as i32;
                        padding[point.token]=false;
                    }
                }
                values.select(2,int(tokens,[layout.width],&device))
                    .mask_fill(boolean(padding,[1,1,layout.width],&device),fill)
            };
            let sum=self.byte_sums.as_ref().map(|_|compact(
                selected(&saved.byte_sums.as_ref().expect("tempered held law requires byte sums")[endpoint]),0.0));
            let mut potential=compact(selected(&saved.endpoints[endpoint]),f32::NEG_INFINITY)/f64::from(self.temperature);
            if let Some(sum)=&sum {potential=potential+sum.clone();}
            let query=self.query_source.as_ref().and_then(|source|source.laws.as_ref())
                .map(|_|selected(&saved.byte_queries[endpoint]));
            if query.is_none() {
                assert_eq!(self.byte_dims(endpoint)[3],1,"held byte queries need source metadata");
            }
            (field,potential,sum,query)
        });
        let query_source=self.query_source.as_ref().map(|source| {
            let expand=|t:&Tensor<3>|{let [_,tokens,bytes]=t.dims();t.clone().narrow(0,document,1).expand([n,tokens,bytes])};
            let expand_mask=|t:&Tensor<3,Bool>|{let [_,tokens,bytes]=t.dims();t.clone().narrow(0,document,1).expand([n,tokens,bytes])};
            let expand_alias=|t:&Tensor<3,Int>|{let [_,tokens,bytes]=t.dims();t.clone().narrow(0,document,1).expand([n,tokens,bytes])};
            let laws=source.laws.as_ref().map(|laws|std::array::from_fn(|f| {
                let old=&laws[f];
                let (query,tilt)=match &replacement {
                    Some((field,_,_,Some(query))) if *field==f+1=>(query.clone(),None),
                    _=>(pick3(&old.query),old.tilt.as_ref().map(|tilt|ByteTilt {
                        canonical:pick3(&tilt.canonical),alias:expand_alias(&tilt.alias),
                        log_partition:pick3(&tilt.log_partition),temperature:tilt.temperature,
                    })),
                };
                FactoredByteLaw{query,source:expand(&old.source),outside:expand_mask(&old.outside),tilt}
            }));
            QuerySource{source:expand(&source.source),outside:expand_mask(&source.outside),tokens:source.tokens.clone(),laws}
        });
        Self {
            documents:lists.iter().enumerate().map(|(row,list)|ChainDocument{row,source_document:self.documents[document].source_document,
                slots:(0..list.len()).collect()}).collect(),
            counts:lists.iter().map(Vec::len).collect(),
            potentials:std::array::from_fn(|f|match &replacement {
                Some((field,potential,..)) if *field==f=>potential.clone(),
                _=>pick3(&self.potentials[f]),
            }),
            tables:self.tables.each_ref().map(|t|t.clone().narrow(0,document,1)),
            gates:pick5(&self.gates),initial_gates:self.initial_gates.clone().narrow(0,document,1).expand([n,self.initial_gates.dims()[1]]),
            virtual_evidence:self.virtual_evidence.as_ref().map(|v|VirtualEvidence{values:v.values.each_ref().map(pick3),
                byte_factors:v.byte_factors.as_ref().map(|f| f.select(std::iter::repeat_n(document,n), pick3, pick4))}),
            log_initial:self.log_initial.clone(),log_transition:self.log_transition.clone(),role_log_transitions:self.role_log_transitions.clone(),
            groups:self.groups,no_relation:self.no_relation,rows:n,queries:width,temperature:self.temperature,
            byte_sums:self.byte_sums.as_ref().map(|sums|std::array::from_fn(|f|match &replacement {
                Some((field,_,Some(sum),_)) if *field==f+1=>sum.clone(),
                _=>pick3(&sums[f]),
            })),
            #[cfg(test)]
            byte_log_probabilities:self.byte_log_probabilities.each_ref().map(|law|
                if law.dims()[0]==0 {law.clone()}else{pick4(law)}),
            query_source,endpoint_layout:None,
            endpoint_order:self.endpoint_order.as_ref().map(|order|order.subset(&vec![document;n])),
        }
    }

    /// Byte-law and shared table elements one pass takes together
    /// (`ConditionPass::left_out_canonical_marginals`, `slot_queries`).
    const HELD_ROW_ELEMENTS:usize=1<<26;

    /// Log probability of each proposed canonical event, including local EMPTY.
    pub fn proposal_log_probabilities(&self,pass:&ConditionPass,proposal:&ChainSample)->FieldLogProbabilities {
        let fields:Vec<_>=pass.condition.iter().map(|document|{
            document.fields.iter().enumerate().flat_map(|(slot,fields)|{
                fields.iter().enumerate().filter(|(_,evidence)|matches!(evidence,FieldEvidence::Hidden))
                    .map(move |(field,_)|FieldRef{slot,field})
            }).collect()
        }).collect();
        self.proposal_log_probabilities_for_fields(pass,proposal,&fields)
    }

    /// Scores only the requested fields of each document; other entries are `None`.
    pub fn proposal_log_probabilities_for_fields(&self,pass:&ConditionPass,proposal:&ChainSample,
        requested:&[Vec<FieldRef>])->FieldLogProbabilities {
        let scored=pass.scored_proposal(proposal,requested);
        let mut scores:FieldLogProbabilities=pass.call.counts.iter().map(|&slots|vec![[None;CHAIN_FIELDS];slots]).collect();
        for (document,fields) in requested.iter().enumerate() {
            for &FieldRef{slot,field} in fields {
                let event=scored.fields[document][slot][field].as_ref().expect("requested proposal score");
                scores[document][slot][field]=Some(event.log_probability);
            }
        }
        scores
    }

    /// Log P(held value | all other observations) under the saved field law. Every
    /// replacement reuses the incoming and outgoing messages of that slot.
    pub fn held_log_probabilities(&self,pass:&ConditionPass,held:&HeldRows)->Result<FieldLogProbabilities,String> {
        let call=&pass.call;
        let mut scores:FieldLogProbabilities=call.counts.iter().map(|&n|vec![[None;CHAIN_FIELDS];n]).collect();
        let fields=(0..CHAIN_FIELDS).filter(|&field|held.held.iter().flatten().any(|flags|flags[field])).collect::<Vec<_>>();
        if fields.is_empty() {return Ok(scores);}
        let slots=fields.iter().flat_map(|&field|{
            let slots=(0..call.dims().1).filter(|&slot|held.held.iter().any(|doc|doc.get(slot).is_some_and(|fields|fields[field])))
                .collect::<Vec<_>>();
            [slots.clone(),slots]
        }).collect::<Vec<_>>();
        let variants=fields.iter().flat_map(|&field|{
            let held_call=call.held_field(held,field);
            let mut rest=pass.condition.clone();
            for (d,doc) in rest.iter_mut().enumerate(){for (s,fields) in doc.fields.iter_mut().enumerate(){
                if held.held[d][s][field]{fields[field]=FieldEvidence::Hidden;}
            }}
            [pass.inputs_at(&held_call,field,&pass.condition),pass.inputs_at(&held_call,field,&rest)]
        }).collect::<Vec<_>>();
        let (_,masses)=pass.replacement_partitions(&pass.forward,pass.right(),&variants,&slots,None);
        for (&field,pair) in fields.iter().zip(masses.chunks(2)) {
            let (joint,other)=(&pair[0],&pair[1]);
            for (d,doc) in scores.iter_mut().enumerate(){for (s,fields) in doc.iter_mut().enumerate(){
                if !held.held[d][s][field] {continue;}
                let i=d*call.dims().1+s;
                let score=joint[i]-other[i];
                // Both log masses come from f32 contractions along the document's field chain.
                // Allow accumulated rounding of their difference at the scale of these masses.
                let rounding=f64::from(f32::EPSILON)*(1.0+joint[i].abs().max(other[i].abs()))
                    *(call.counts[d]*CHAIN_FIELDS) as f64;
                if !other[i].is_finite() || score.is_nan() || score==f64::INFINITY || score>rounding {
                    return Err(format!("invalid held log probability at document {d}, slot {s}, field {field}"));
                }
                fields[field]=Some(score.min(0.0));
            }}
        }
        Ok(scores)
    }

    pub fn dependence(&self,base:&ConditionPass,proposal:&ChainSample,candidates:&[Vec<FieldRef>])->Vec<Vec<f64>> {
        let call=&base.call;
        let mut result:Vec<_>=candidates.iter().map(|list|vec![0.0;list.len()]).collect();
        if candidates.iter().all(Vec::is_empty){return result;}
        let scored=base.scored_proposal(proposal,candidates);
        let mut all=base.condition.clone();
        for (d,list) in candidates.iter().enumerate(){for at in list{
            let event=scored.fields[d][at.slot][at.field].as_ref().expect("scored dependence candidate");
            all[d].fields[at.slot][at.field]=event.evidence.clone();
        }}
        // Per candidate field, every candidate of it back at its condition: every variant's
        // partitions from one replacement pass.
        let fields=(0..CHAIN_FIELDS).filter(|&field|candidates.iter().flatten().any(|at|at.field==field)).collect::<Vec<_>>();
        let slots=fields.iter().map(|&field|{
            let mut slots=candidates.iter().flatten().filter(|at|at.field==field).map(|at|at.slot).collect::<Vec<_>>();
            slots.sort_unstable();
            slots.dedup();
            slots
        }).collect::<Vec<_>>();
        let banks=base.banks.as_ref().expect("candidate slots have field banks");
        let reused=std::array::from_fn(|field|(!fields.contains(&field)).then_some(&base.inputs));
        let joint=call.inputs_with(&all,&base.condition,banks,Some(reused),#[cfg(test)] None);
        let intrinsic=call.intrinsic();
        let forward=likelihood_forward(&joint,&intrinsic,&base.transfer,Some(base.forward.log_normalisers.clone()));
        let right=backward(&joint,&intrinsic,&base.transfer,&forward,None).empty_beta;
        let variants=fields.iter().map(|&field|{
            let mut rest=all.clone();
            for (d,list) in candidates.iter().enumerate(){for at in list.iter().filter(|at|at.field==field){
                rest[d].fields[at.slot][field]=base.condition[d].fields[at.slot][field].clone();
            }}
            let reused=std::array::from_fn(|f|Some(if f==field {&base.inputs} else {&joint}));
            call.inputs_with(&rest,&base.condition,banks,Some(reused),#[cfg(test)] None)
        }).collect::<Vec<_>>();
        let (log_z,denominators)=base.replacement_partitions(&forward,&right,&variants,&slots,Some(forward.log_evidence.clone()));
        for (&field,denom) in fields.iter().zip(&denominators) {
            for (d,list) in candidates.iter().enumerate(){for (i,at) in list.iter().enumerate().filter(|(_,at)|at.field==field){
                let alone=scored.fields[d][at.slot][field].as_ref().expect("scored dependence candidate").log_probability;
                result[d][i]=(log_z[d]-denom[d*call.dims().1+at.slot]-alone).abs();
            }}
        }
        result
    }
}

/// Tree emissions at a program's root and below its two endpoint edges.
struct ProgramMessages {
    rows:Vec<f64>,
    relation:Vec<f64>,
    role_tails:[Vec<f64>;2],
    role_ends:[Vec<f64>;2],
}

/// Draw the rectangle given the root, retaining one scalar per rectangle.
/// Only the selected rectangle's start and end messages cross to the host.
fn draw_ordered_entry(
    program:&SlotProgram,segment:usize,row:usize,root_edge:&[f64],
    gated:&crate::chain_kernels::SlotTransfers,uniform:f64,
)->([Vec<PointerEndpoint>;2],Vec<f64>,Vec<f64>) {
    use crate::chain_kernels::{log_sum_dim,ordered_tail};
    let document=program.gates[row];
    let mut weights=Vec::new();
    program.visit_ordered_chunks(segment,Some(row),gated,|chunk|{
        let root=crate::plan::float(root_edge.iter().map(|&weight|weight as f32).collect(),
            [1,root_edge.len()],&chunk.leaves[0].device());
        weights.extend(host(log_sum_dim(ordered_tail(segment,&chunk,gated,document)+root,1)));
        true
    });
    let mut pick=categorical(&weights,uniform);
    let mut selected=None;
    program.visit_ordered_chunks(segment,Some(row),gated,|chunk|{
        if pick>=chunk.points.len() {
            pick-=chunk.points.len();
            return true;
        }
        let tail=ordered_tail(segment,&chunk,gated,document).narrow(0,pick,1);
        let end=chunk.leaves[1].clone().narrow(0,pick,1);
        let mut values=host(Tensor::cat(vec![tail,end],0));
        let end=values.split_off(root_edge.len());
        selected=Some((chunk.points[pick].clone(),values,end));
        false
    });
    selected.expect("sampled ordered rectangle exists")
}

fn sum_log_weights(weights: impl Iterator<Item = f64> + Clone) -> f64 {
    let shift = weights.clone().fold(f64::NEG_INFINITY, f64::max);
    if shift == f64::NEG_INFINITY {
        return shift;
    }
    shift + weights.map(|weight| (weight - shift).exp()).sum::<f64>().ln()
}

/// The endpoint potential includes the full byte partition. Replace that
/// partition with the mass of the selected aliases before drawing the token.
fn sample_restricted(
    points: &[PointerEndpoint],
    except: bool,
    values: &[f64],
    classes: usize,
    bytes: usize,
    token_score: impl Fn(usize, f64) -> f64,
    [token_uniform, byte_uniform]: [f64; 2],
) -> PointerEndpoint {
    if except {
        let allowed = |token, byte_offset| {
            if points.binary_search(&PointerEndpoint { token, byte_offset }).is_ok() {
                f64::NEG_INFINITY
            } else {
                values[token * bytes + byte_offset]
            }
        };
        let weights = (0..classes)
            .map(|token| token_score(token, sum_log_weights((0..bytes).map(|byte| allowed(token, byte)))))
            .collect::<Vec<_>>();
        let token = categorical(&weights, token_uniform);
        let byte_offset = categorical_by(bytes, |byte| allowed(token, byte), byte_uniform);
        return PointerEndpoint { token, byte_offset };
    }

    let mut start = 0;
    let groups = points.chunk_by(|a, b| a.token == b.token).map(|aliases| {
        let range = start..start + aliases.len();
        start = range.end;
        range
    }).collect::<Vec<_>>();
    let group = categorical_by(groups.len(), |i| {
        token_score(i, sum_log_weights(values[groups[i].clone()].iter().copied()))
    }, token_uniform);
    let range = groups[group].clone();
    points[range.start + categorical(&values[range], byte_uniform)]
}

struct GenericDraw {
    programs:Vec<Option<ProgramMessages>>,
    plain_tails:[Vec<f64>;2],
    plain_ends:[Vec<f64>;2],
    out:Vec<f64>,positive:Vec<f64>,empty:Vec<f64>,
    log_weights:Vec<f64>,log_gates:Vec<f64>,log_normalisers:Vec<f64>,
}

#[derive(Clone,Copy)]
enum DrawSpec<'a> {
    Token(usize),
    Point(PointerEndpoint),
    Tokens{document:usize,except:&'a[usize]},
    Aliases{document:usize,points:&'a[PointerEndpoint],except:bool},
}

impl<'a> DrawSpec<'a> {
    fn leaf(leaf:Leaf,program:&'a SlotProgram)->Self {
        match leaf {
            Leaf::Value(_,token)=>Self::Token(token),
            Leaf::EndpointValue(_,point)=>Self::Point(point),
            Leaf::Plain(document)=>Self::Tokens{document,except:&[]},
            Leaf::Except(document,mask)=>Self::Tokens{document,except:&program.masks[mask]},
            Leaf::EndpointSet(document,mask)|Leaf::EndpointExcept(document,mask)=>Self::Aliases {
                document,points:&program.endpoint_masks[mask],except:matches!(leaf,Leaf::EndpointExcept(..)),
            },
        }
    }

    fn plain(field:&'a FieldEvidence,document:usize)->Self {
        match field {
            FieldEvidence::EndpointValues(points)=>Self::Aliases{document,points,except:false},
            _=>Self::Tokens{document,except:&[]},
        }
    }

    fn uniforms(self,field:usize,next:&mut impl FnMut()->f64)->[f64;2] {
        match self {
            Self::Point(_)|Self::Token(_)=>[0.0;2],
            _=>[next(),if field==RELATION {0.0}else{next()}],
        }
    }
}

enum FieldDrawValues {
    Tokens(Vec<usize>),
    Aliases { points: Vec<PointerEndpoint>, except: bool },
}

struct FieldDraw {
    source_document: usize,
    target: (usize, usize),
    state: usize,
    uniforms: [f64; 2],
    values: FieldDrawValues,
}

impl FieldDraw {
    fn included_aliases(&self) -> bool {
        matches!(self.values, FieldDrawValues::Aliases { except: false, .. })
    }

    fn token_count(&self, classes: usize) -> usize {
        match &self.values {
            FieldDrawValues::Aliases { points, except: false } =>
                points.chunk_by(|a, b| a.token == b.token).count(),
            _ => classes,
        }
    }
}

#[derive(Default)]
struct FieldDrawReads {
    events: Option<usize>,
    table: Option<usize>,
    byte_sum: Option<usize>,
}

#[derive(Default)]
struct FieldDrawValuesOnHost {
    events: Vec<f64>,
    table: Vec<f64>,
    byte_sum: Option<Vec<f64>>,
    event_at: usize,
    sum_at: usize,
}

impl FieldDrawReads {
    fn take(self, values: &mut HostValues) -> FieldDrawValuesOnHost {
        FieldDrawValuesOnHost {
            events: self.events.map_or_else(Vec::new, |index| values.take(index)),
            table: self.table.map_or_else(Vec::new, |index| values.take(index)),
            byte_sum: self.byte_sum.map(|index| values.take(index)),
            ..Default::default()
        }
    }
}

fn write_sample_value(
    call: &ChainCall,
    draw: &mut DocumentSample,
    (document, slot): (usize, usize),
    field: usize,
    point: PointerEndpoint,
) {
    if field == RELATION {
        draw.facts[slot][field] = point.token;
    } else {
        let token = call.endpoint_layout.as_ref().map_or(point.token, |layout| layout.physical_token(document, point.token));
        draw.facts[slot][field] = token;
        draw.endpoints[slot][field - 1] = PointerEndpoint { token, byte_offset: point.byte_offset };
    }
}

struct ByteDraw {
    source:(usize,usize,usize),
    target:(usize,usize),
    uniform:f64,
}

/// Device values gathered for one host read: each pushed tensor's values, in push order.
#[derive(Default)]
struct HostReads {tensors:Vec<Tensor<1>>,lengths:Vec<usize>}
impl HostReads {
    fn push<const D:usize>(&mut self,tensor:Tensor<D>)->usize {
        let length=tensor.shape().num_elements();
        self.tensors.push(tensor.reshape([length]));self.lengths.push(length);
        self.lengths.len()-1
    }
    /// One device read of every pushed tensor; `take(index)` hands each one's values out once.
    fn read(self)->HostValues {
        let flat=if self.tensors.is_empty() {Vec::new()} else {host(Tensor::cat(self.tensors,0))};
        let mut start=0;
        HostValues(self.lengths.into_iter().map(|length|{let values=flat[start..start+length].to_vec();start+=length;Some(values)}).collect())
    }
}
struct HostValues(Vec<Option<Vec<f64>>>);
impl HostValues {
    fn take(&mut self,index:usize)->Vec<f64> {self.0[index].take().expect("each read value is taken once")}
}

impl ChainCall {
    fn generic_draw(&self,pass:&ConditionPass)->GenericDraw {
        let mut reads=HostReads::default();
        let mut read_rows=|values:&Tensor<2>|(values.dims()[0]>0).then(||reads.push(values.clone()));
        let programs=pass.inputs.programs.iter().zip(&pass.forward.programs).map(|(program,emitted)|{
            let program=program.as_ref()?;
            let emitted=emitted.as_ref().expect("program emissions kept for FFBS");
            Some((
                read_rows(&emitted.rows),read_rows(&program.segments[0].leaves[0]),
                emitted.role_tail.each_ref().map(&mut read_rows),
                [1,2].map(|role|read_rows(&program.segments[role].leaves[1])),
            ))
        }).collect::<Vec<_>>();
        let tails=pass.forward.plain.as_ref().expect("the plain root emissions").tails.each_ref().map(|tail|reads.push(tail.clone()));
        let ends=[2,4].map(|field|reads.push(pass.inputs.leaves[field].clone()));
        let stack=|reads:&mut HostReads,messages:&[(Tensor<2>,Tensor<1>)]|
            reads.push(Tensor::<2>::stack::<3>(messages.iter().cloned().map(log_masses).collect(),1));
        let empty=reads.push(Tensor::<2>::stack::<3>(pass.forward.relation_entry.iter().enumerate()
            .map(|(slot,message)|log_masses(message.clone())+pass.inputs.empty(slot)).collect(),1));
        let (out,positive)=(stack(&mut reads,&pass.forward.out),stack(&mut reads,&pass.forward.positive));
        let weights=match &self.role_log_transitions {
            Some(weights)=>reads.push(weights.clone()),
            None=>reads.push(self.log_transition.clone()),
        };
        let (gates,normalisers)=(reads.push(self.gates.clone()),reads.push(pass.forward.log_normalisers.clone()));
        let mut values=reads.read();
        let programs=programs.into_iter().map(|program|program.map(|(rows,relation,tails,ends)|{
            let mut rows_at=|index:Option<usize>|index.map_or_else(Vec::new,|i|values.take(i));
            ProgramMessages{
                rows:rows_at(rows),relation:rows_at(relation),
                role_tails:tails.map(&mut rows_at),role_ends:ends.map(&mut rows_at),
            }
        })).collect();
        GenericDraw {
            programs,plain_tails:tails.map(|i|values.take(i)),plain_ends:ends.map(|i|values.take(i)),
            out:values.take(out),positive:values.take(positive),empty:values.take(empty),
            log_weights:values.take(weights),log_gates:values.take(gates),log_normalisers:values.take(normalisers),
        }
    }

    /// Read weights only for sampled states, then turn the saved uniforms into field values.
    fn draw_selected_fields(
        &self,
        pass: &ConditionPass,
        field_draws: &[Vec<FieldDraw>; CHAIN_FIELDS],
        draws: &mut [DocumentSample],
    ) -> [Vec<ByteDraw>; 4] {
        let banks = pass.banks.as_ref().expect("FFBS uses the pass's conditioned banks");
        let (documents, slots, _) = self.dims();
        let padded = self.padded();
        let mut reads = HostReads::default();
        let picked: [_; CHAIN_FIELDS] = std::array::from_fn(|field| {
            let requested = &field_draws[field];
            if requested.is_empty() {
                return None;
            }

            let bank = &banks[field];
            let classes = bank.potential.dims()[2];
            let [table_documents, _, states] = bank.table.dims();
            let (event, _) = self.leaf_event(bank, &pass.condition, field, &padded);
            let device = event.device();
            let mut rows = Vec::new();
            let mut state_bases = Vec::new();
            let mut table_rows = BTreeMap::new();
            let mut except_rows = Vec::new();
            let mut alias_events = Vec::new();
            let mut alias_states = Vec::new();
            let mut included_bytes = Vec::new();
            for draw in requested {
                let (document, (_, slot)) = (draw.source_document, draw.target);
                let table_document = if table_documents == 1 { 0 } else { document };
                match &draw.values {
                    FieldDrawValues::Aliases { points, except: false } => {
                        for aliases in points.chunk_by(|a, b| a.token == b.token) {
                            let token = aliases[0].token;
                            alias_events.extend([document as i32, slot as i32, token as i32]);
                            alias_states.extend([table_document as i32, token as i32, draw.state as i32]);
                        }
                        included_bytes.extend(points.iter().map(|&point| (document, slot, point)));
                    }
                    _ => {
                        let row = (document * slots + slot) as i32;
                        rows.push(row);
                        table_rows.entry((table_document, draw.state)).or_insert_with(|| {
                            let index = state_bases.len();
                            state_bases.push((table_document * classes * states + draw.state) as i64);
                            index
                        });
                        if matches!(draw.values, FieldDrawValues::Aliases { except: true, .. }) {
                            except_rows.push(row);
                        }
                    }
                }
            }

            let select_rows = |tensor: Tensor<3>, rows: Vec<i32>| {
                let count = rows.len();
                tensor.reshape([documents * slots, classes]).select(0, int(rows, [count], &device))
            };
            let full = if rows.is_empty() {
                FieldDrawReads::default()
            } else {
                // Build the selected token offsets on the device so only the bases cross from the host.
                let count = state_bases.len();
                let index_device = (&device, burn::tensor::DType::I64);
                let bases = Tensor::<2, Int>::from_data(TensorData::new(state_bases, [count, 1]), index_device);
                let offsets = Tensor::<1, Int>::arange_step(0..(classes * states) as i64, states, index_device);
                let indices = (bases + offsets.reshape([1, classes])).reshape([count * classes]);
                let table = bank.table.clone().reshape([table_documents * classes * states])
                    .select(0, indices).reshape([count, classes]);
                FieldDrawReads {
                    events: Some(reads.push(select_rows(event.clone(), rows))),
                    table: Some(reads.push(table)),
                    byte_sum: bank.byte_sum.as_ref().filter(|_| !except_rows.is_empty()).map(|sum|
                        reads.push(select_rows(sum.clone(), except_rows))),
                }
            };
            let sparse = if alias_events.is_empty() {
                FieldDrawReads::default()
            } else {
                let count = alias_events.len() / 3;
                let at = int(alias_events, [count, 3], &device);
                let states = int(alias_states, [count, 3], &device);
                FieldDrawReads {
                    events: Some(reads.push(event.gather_nd::<2, 1>(at.clone()))),
                    table: Some(reads.push(bank.table.clone().gather_nd::<2, 1>(states))),
                    byte_sum: bank.byte_sum.as_ref().map(|sum| reads.push(sum.clone().gather_nd::<2, 1>(at))),
                }
            };
            let included_bytes = (!included_bytes.is_empty()).then(|| {
                let law = bank.byte_law.as_ref().expect("endpoint byte law");
                reads.push(law.gather(&included_bytes) / f64::from(self.temperature))
            });
            Some(([full, sparse], included_bytes, table_rows))
        });

        let mut values = reads.read();
        let mut byte_draws: [Vec<ByteDraw>; 4] = std::array::from_fn(|_| Vec::new());
        for (field, picked) in picked.into_iter().enumerate() {
            let Some((picked, included_bytes, table_rows)) = picked else { continue; };
            let bank = &banks[field];
            let classes = bank.potential.dims()[2];
            let table_documents = bank.table.dims()[0];
            let bytes = bank.byte_law.as_ref().map_or(0, |law| law.dims()[3]);
            let mut picked = picked.map(|rows| rows.take(&mut values));
            let alias_bytes = included_bytes.map(|index| values.take(index)).unwrap_or_default();
            let mut byte_at = 0;
            for draw in &field_draws[field] {
                let included_aliases = draw.included_aliases();
                let picked = &mut picked[usize::from(included_aliases)];
                let count = draw.token_count(classes);
                let event = &picked.events[picked.event_at..picked.event_at + count];
                let table_at = if included_aliases { picked.event_at } else {
                    let document = if table_documents == 1 { 0 } else { draw.source_document };
                    table_rows[&(document, draw.state)] * classes
                };
                let table = &picked.table[table_at..table_at + count];
                picked.event_at += count;
                let (document, (_, slot)) = (draw.source_document, draw.target);
                let point = match &draw.values {
                    FieldDrawValues::Tokens(except) => {
                        let token = categorical_by(classes, |token| {
                            if except.contains(&token) {
                                f64::NEG_INFINITY
                            } else {
                                event[token] + table[token]
                            }
                        }, draw.uniforms[0]);
                        if bytes > 1 {
                            byte_draws[field - 1].push(ByteDraw {
                                source: (document, slot, token), target: draw.target, uniform: draw.uniforms[1],
                            });
                        }
                        PointerEndpoint { token, byte_offset: 0 }
                    }
                    FieldDrawValues::Aliases { points, except } => {
                        let full_row;
                        let byte_values = if *except {
                            let law = bank.byte_law.as_ref().expect("endpoint byte law");
                            full_row = host(law.rows(&[(document, slot)]) / f64::from(self.temperature));
                            &full_row
                        } else {
                            let slice = &alias_bytes[byte_at..byte_at + points.len()];
                            byte_at += points.len();
                            slice
                        };
                        let sums = picked.byte_sum.as_ref().map(|all| &all[picked.sum_at..picked.sum_at + count]);
                        picked.sum_at += count;
                        let score = |index, log_mass| {
                            event[index] - sums.map_or(0.0, |sum| sum[index]) + log_mass + table[index]
                        };
                        sample_restricted(points, *except, byte_values, classes, bytes, score, draw.uniforms)
                    }
                };
                write_sample_value(self, &mut draws[draw.target.0], draw.target, field, point);
            }
        }
        byte_draws
    }

    /// Draw roots backward through their inter-slot transitions. Conditional on
    /// a root and a positive program row, draw both endpoint roles independently.
    pub fn sample(&self,pass:&ConditionPass,uniforms:&ChainUniforms)->ChainSample {
        let call=&pass.call;
        let (documents,slots,states)=call.dims();
        assert_eq!(uniforms.documents.len(),documents);
        if slots==0 {
            return ChainSample{documents:(0..documents).map(|_|DocumentSample{count:0,facts:vec![],endpoints:vec![]}).collect()};
        }
        let cache=pass.generic_draw.get_or_init(||call.generic_draw(pass));
        let groups=call.groups;
        let width=states/groups;
        let gate_edges=call.gates.dims()[2];
        let edges=pass.transfer.edge_count(gate_edges);
        let transfers=crate::chain_kernels::slot_transfers(&pass.inputs,&pass.transfer,pass.forward.log_normalisers.clone());
        let transfer=|d:usize,slot:usize,edge:usize,from:usize,to:usize|{
            let row=d*slots+slot;
            let normaliser=cache.log_normalisers[(row*edges+if edges==1 {0}else{edge})*states+from];
            if normaliser==f64::NEG_INFINITY {return f64::NEG_INFINITY;}
            let weight_edge=if call.role_log_transitions.is_some() {edge}else{0};
            let gate_edge=if gate_edges==1 {0}else{edge};
            cache.log_weights[(weight_edge*states+from)*states+to]
                +cache.log_gates[((row*gate_edges+gate_edge)*groups+from/width)*groups+to/width]-normaliser
        };
        let mut draws=Vec::with_capacity(documents);
        let mut field_draws: [Vec<FieldDraw>; CHAIN_FIELDS] = std::array::from_fn(|_| Vec::new());
        for d in 0..documents {
            let count=call.counts[d];
            let u=&uniforms.documents[d];
            assert!(u.len()>=ChainUniforms::per_document(count));
            let inactive=PointerEndpoint{token:call.physical_endpoint_width(),byte_offset:0};
            let mut draw = DocumentSample {
                count: 0,
                facts: vec![[call.no_relation, inactive.token, inactive.token, inactive.token, inactive.token]; count],
                endpoints: vec![[inactive; 4]; count],
            };
            if count!=0 {
                let mut root=categorical_by(states,|z|cache.out[(d*slots+count-1)*states+z],u[0]);
                for slot in (0..count).rev() {
                    let mut cursor=1+24*slot;
                    let mut next=||{let value=u[cursor];cursor+=1;value};
                    let row_at=(d*slots+slot)*states;
                    let empty=categorical(&[cache.positive[row_at+root],cache.empty[row_at+root]],next())==1;
                    if !empty {
                        let row_uniform=next();
                        let selected=pass.inputs.programs[slot].as_ref().filter(|program|!program.plain_documents.contains(&d))
                            .map(|program|{
                                let tape=cache.programs[slot].as_ref().expect("program emissions");
                                let row=categorical_by(program.targets.len(),|row|{
                                    let weight:f32=program.targets[row].iter().filter(|(target,_)|*target==d)
                                        .map(|(_,weight)|*weight).sum();
                                    let weight = f64::from(weight).ln();
                                    #[cfg(test)]
                                    let weight = weight + f64::from(program.log_row_weight(row));
                                    tape.rows[row*states+root]+weight
                                },row_uniform);
                                (program,tape,row)
                            });
                        let mut draw_field = |field: usize, state, spec: DrawSpec<'_>, uniforms| {
                            let (source_document, values) = match spec {
                                DrawSpec::Point(point) => return write_sample_value(call, &mut draw, (d, slot), field, point),
                                DrawSpec::Token(token) => return write_sample_value(
                                    call, &mut draw, (d, slot), field, PointerEndpoint { token, byte_offset: 0 },
                                ),
                                DrawSpec::Tokens { document, except } => (document, FieldDrawValues::Tokens(except.to_vec())),
                                // The original alias uniforms have already been assigned, even for one point.
                                DrawSpec::Aliases { points: [point], except: false, .. } =>
                                    return write_sample_value(call, &mut draw, (d, slot), field, *point),
                                DrawSpec::Aliases { document, points, except } => {
                                    let mut points = points.to_vec();
                                    points.sort_unstable();
                                    points.dedup();
                                    (document, FieldDrawValues::Aliases { points, except })
                                }
                            };
                            field_draws[field].push(FieldDraw { source_document, target: (d, slot), state, uniforms, values });
                        };
                        for role in (0..2).rev() {
                            let fields=[2*role+1,2*role+2];
                            let segment=role+1;
                            let document=selected.map_or(d,|(program,_,row)|program.gates[row]);
                            let root_edge=(0..states).map(|start|transfer(document,slot,fields[0],root,start)).collect::<Vec<_>>();
                            let entry_uniform=next();
                            let ordered;
                            let (specs,tail,end):([DrawSpec<'_>;2],&[f64],&[f64])=match selected {
                                Some((program,_,row)) if program.ordered[role].iter().any(|pair|pair.owner==row)=>{
                                    ordered=draw_ordered_entry(program,segment,row,&root_edge,&transfers(slot),entry_uniform);
                                    let specs=ordered.0.each_ref().map(|points|match points.as_slice() {
                                        [point]=>DrawSpec::Point(*point),
                                        _=>DrawSpec::Aliases{document,points,except:false},
                                    });
                                    (specs,&ordered.1,&ordered.2)
                                }
                                Some((program,tape,row))=>{
                                    let part=&program.segments[segment];
                                    let entries=part.owners.iter().enumerate().filter_map(|(i,&owner)|(owner==row).then_some(i)).collect::<Vec<_>>();
                                    let entry=entries[categorical_by(entries.len(),|i|{
                                        let offset=entries[i]*states;
                                        sum_log_weights((0..states).map(|z|root_edge[z]+tape.role_tails[role][offset+z]))
                                    },entry_uniform)];
                                    let a=entry*states;
                                    (std::array::from_fn(|side|DrawSpec::leaf(part.specs[side][entry].1,program)),
                                        &tape.role_tails[role][a..a+states],&tape.role_ends[role][a..a+states])
                                }
                                None=>{
                                    (fields.map(|field|DrawSpec::plain(&pass.condition[d].fields[slot][field],d)),
                                        &cache.plain_tails[role][row_at..row_at+states],&cache.plain_ends[role][row_at..row_at+states])
                                }
                            };
                            let start=categorical_by(states,|z|root_edge[z]+tail[z],next());
                            let field_uniforms=std::array::from_fn::<_,2,_>(|side|specs[side].uniforms(fields[side],&mut next));
                            let end=categorical_by(states,|z|end[z]+transfer(document,slot,fields[1],start,z),next());
                            let role_states=[start,end];
                            for side in 0..2 {
                                let field=fields[side];
                                draw_field(field, role_states[side], specs[side], field_uniforms[side]);
                            }
                        }
                        let relation_uniform=next();
                        let spec=match selected {
                            Some((program,tape,row))=>{
                                let relation=&program.segments[0];
                                let entry=categorical_by(relation.owners.len(),|entry|if relation.owners[entry]==row {
                                    tape.relation[entry*states+root]
                                }else{f64::NEG_INFINITY},relation_uniform);
                                DrawSpec::leaf(relation.specs[0][entry].1,program)
                            }
                            None=>DrawSpec::plain(&pass.condition[d].fields[slot][RELATION],d),
                        };
                        draw_field(RELATION, root, spec, spec.uniforms(RELATION, &mut next));
                    }
                    if slot>0 {
                        root=categorical_by(states,|z|cache.out[(d*slots+slot-1)*states+z]+transfer(d,slot,0,z,root),next());
                    }
                }
            }
            draws.push(draw);
        }
        let byte_draws = call.draw_selected_fields(pass, &field_draws, &mut draws);
        for draw in &mut draws {
            draw.count = draw.facts.iter().filter(|fact| fact[RELATION] != call.no_relation).count();
        }
        // Unrestricted token events do not need their byte values until after
        // all states and tokens have been drawn. Gather those token rows once.
        let mut reads=HostReads::default();
        let byte_rows=std::array::from_fn::<_,4,_>(|field|{
            (!byte_draws[field].is_empty()).then(|| {
                let entries=byte_draws[field].iter().map(|draw|draw.source).collect::<Vec<_>>();
                reads.push(call.byte_law(field).token_rows(&entries)/f64::from(call.temperature))
            })
        });
        let mut rows=reads.read();
        for (field,index) in byte_rows.into_iter().enumerate() {
            if let Some(index)=index {
                let bytes=call.byte_dims(field)[3];
                for (draw,law) in byte_draws[field].iter().zip(rows.take(index).chunks_exact(bytes)) {
                    draws[draw.target.0].endpoints[draw.target.1][field].byte_offset=categorical(law,draw.uniform);
                }
            }
        }
        ChainSample{documents:draws}
    }
}

#[cfg(test)]
#[path = "chain_queries_tests.rs"]
mod tests;
