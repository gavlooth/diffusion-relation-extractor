//! Queries of the same local-EMPTY joint used by the likelihood. Positive
//! endpoints are exact (token, byte) aliases; canonical events sum aliases.
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use std::cell::OnceCell;
use crate::chain_circuit::*;
use crate::chain_kernels::{Boundary, ChainInputs, Forward, Transfer, backward, forward, log_masses, Leaf, SlotProgram};
use crate::chain_gated::GATED_ELEMENTS;
use crate::field_state::FieldReference;
use crate::pointer::PointerEndpoint;
use crate::plan::{boolean,int};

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
    posterior: OnceCell<HostPosterior>,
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
}

/// One slot of a document under its own evidence and condition (`ChainCall::slot_queries`).
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct SlotQuery {pub slot:usize,pub evidence:[FieldEvidence;CHAIN_FIELDS],pub condition:[FieldEvidence;CHAIN_FIELDS]}

/// The answers of `ChainCall::slot_queries`: the condition's log Z per chain document, the log Z
/// of each log evidence query, and each law query's relation law (local EMPTY at the no-relation
/// class, as in `FieldMarginals::relation`).
#[derive(Clone,Debug)]
pub struct SlotAnswers {pub log_condition:Vec<f64>,pub log_evidence:Vec<f64>,pub relation:Vec<Vec<f64>>}

/// A posterior's log masses on the host.
struct HostPosterior {
    log_relation: Vec<f64>,
    log_aliases: [Vec<f64>;4],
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
        let inputs=match &banks {Some(banks)=>call.inputs_with(evidence,condition,banks,None),None=>call.inputs(evidence,condition)};
        let forward=forward(&inputs,&intrinsic,&transfer,true);
        Self {call,banks,inputs,transfer,forward,own:evidence==condition,condition:condition.to_vec(),physical_condition:None,generic_draw:OnceCell::new(),
            swept:OnceCell::new(),posterior:OnceCell::new(),right:OnceCell::new()}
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

    /// Physical-layout marginals of this condition, retaining the messages for held-value queries.
    pub fn evidence_posterior(&self)->EvidencePosterior {
        let call=&self.call;
        let (documents,slots,_)=call.dims();
        let (log_evidence,log_relation,log_aliases)=if slots==0 {
            let device=call.gates.device();
            let relation=Tensor::full([call.rows,call.queries,call.potentials[0].dims()[2]],f32::NEG_INFINITY,&device);
            let aliases=call.byte_log_probabilities.each_ref().map(|value|{
                let [_,_,_,bytes]=value.dims();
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
        call.inputs_with(evidence,&self.condition,&banks,Some((&self.inputs,field)))
    }

    /// Contract each replacement slot of every variant (inputs of one evidence each) against
    /// this pass's prefix and suffix of that slot; per variant, document d's slot s at d·Q + s.
    /// Other slots' replacements never enter a slot's leave-one-out partition, so every variant's
    /// slots are contracted together as rows of one pass (variant- then slot-major), as many per
    /// pass as keep the pass's gated partial products (G·rows·S elements) within `GATED_ELEMENTS`:
    /// the plain slots by the plain chain, the program slots as one stacked program. One host read.
    fn replacement_partitions(&self,variants:&[ChainInputs])->Vec<Vec<f64>>{
        use crate::chain_kernels::{add_messages,log_total,positive_slot,weigh};
        let (d,q,states)=self.call.dims();
        if q==0||variants.is_empty() {return vec![Vec::new();variants.len()];}
        let right=self.right();
        let device=self.call.gates.device();
        let (plain,programs):(Vec<(usize,usize)>,Vec<(usize,usize)>)=(0..variants.len()).flat_map(|k|(0..q).map(move |s|(k,s)))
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
        let (entries,after)=(messages(&self.forward.relation_entry),messages(right));
        let per_row=groups*states+query_edge_elements(&self.transfer,gate_edges,states,false);
        let per_pass=(GATED_ELEMENTS/(d*per_row).max(1)).max(1);
        let chunks=plain.chunks(per_pass).map(|chunk|(chunk,false)).chain(programs.chunks(per_pass).map(|chunk|(chunk,true)));
        let masses=chunks.map(|(chunk,program)|{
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
            let (positive,_)=positive_slot(stack.as_ref(),entry.clone(),&gated,
                |field|leaves[field].clone().select(0,rows.clone()),false);
            let (x,scale)=add_messages(positive,weigh(entry.0,entry.1,empty.clone().select(0,rows)));
            let (b,bs)=(after.0.clone().select(0,at.clone()),after.1.clone().select(0,at));
            log_total(x+b)+scale+bs
        }).collect::<Vec<_>>();
        // Rows are the plain (variant, slot) pairs, then the program pairs, D documents each:
        // back to variant, document, slot order.
        let order=plain.iter().chain(&programs).copied().collect::<Vec<_>>();
        let mut inverse=vec![0;variants.len()*d*q];
        for (row,&(k,s)) in order.iter().enumerate() {for document in 0..d {inverse[(k*d+document)*q+s]=(row*d+document) as i32;}}
        let masses=host(Tensor::cat(masses,0).select(0,int(inverse,[variants.len()*d*q],&device)));
        masses.chunks(d*q).map(<[f64]>::to_vec).collect()
    }

    fn posterior(&self)->&HostPosterior {
        self.posterior.get_or_init(||{
            let (relation,aliases)=self.swept_posterior().clone();
            HostPosterior {log_relation:host(relation),log_aliases:aliases.map(host)}
        })
    }

    /// The held-row conditional law at each requested row and field (`at[d][s][f]`) of the
    /// condition, per field with requested rows. Remove precisely one observation; keep
    /// paired-mention and tuple constraints in the posterior.
    pub fn left_out_canonical_marginals(&self,at:&[Vec<[bool;CHAIN_FIELDS]>],held:&HeldRows,reference:&FieldReference)
        ->Result<Vec<(usize,CanonicalFieldMarginals)>,String>{
        let laws=self.left_out_laws(at,held,ChainCall::HELD_ROW_ELEMENTS)?;
        laws.into_iter().map(|(field,relation,aliases)|Ok((field,self.call.project_canonical(relation,aliases,reference)?))).collect()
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
        let (base,condition)=(&self.call,&self.condition);
        if at.len()!=base.counts.len()||at.iter().zip(&base.counts).any(|(a,&n)|a.len()!=n){
            return Err("invalid held marginal row selection".into());
        }
        let device=base.gates.device();let (documents,slots,states)=base.dims();let r=base.potentials[0].dims()[2];
        let fields=(0..CHAIN_FIELDS).filter(|&f|at.iter().flatten().any(|flags|flags[f])).collect::<Vec<_>>();
        let none=|columns:usize|Tensor::<2>::full([documents*slots,columns],f32::NEG_INFINITY,&device);
        let mut laws=fields.iter().map(|&field|(field,none(r),
            base.byte_log_probabilities.each_ref().map(|p|{let [_,_,t,c]=p.dims();none(t*c)})))
            .collect::<Vec<_>>();
        if !fields.is_empty() {
            // Slot-major [Q·D,S]: row s·D + d is document d's message at slot s.
            let messages=|list:&[(Tensor<2>,Tensor<1>)]|(Tensor::cat(list.iter().map(|m|m.0.clone()).collect(),0),
                Tensor::cat(list.iter().map(|m|m.1.clone()).collect(),0));
            let start=messages(&self.forward.relation_entry);
            let end=messages(self.right());
            let bounds=|d:usize,group:&[usize]| {
                let at=int(group.iter().map(|&s|(s*documents+d) as i32).collect(),[group.len()],&device);
                Boundary{start:(start.0.clone().select(0,at.clone()),start.1.clone().select(0,at.clone())),
                    end:(end.0.clone().select(0,at.clone()),end.1.clone().select(0,at))}
            };
            let byte_per_row=base.byte_log_probabilities.iter().map(|p|p.dims()[2..].iter().product::<usize>()).sum::<usize>();
            let tables=base.tables.iter().map(|t|t.dims()[1..].iter().product::<usize>()).sum::<usize>();
            let available=group_elements.saturating_sub(tables);
            let edge_elements=query_edge_elements(&self.transfer,base.gates.dims()[2],states,true);
            let per_row=byte_per_row+edge_elements;
            let gated_row=self.transfer.groups*states;
            let largest=(available/per_row.max(1)).min(GATED_ELEMENTS/gated_row.max(1)).max(1);
            let mut checks=Vec::new();
            for (field,relation,aliases) in &mut laws {
                // All independent rows of one document read the same table.
                // Grouping by changed field also lets each pick read that field from the held rows directly.
                let held_call=base.held_field(held,*field);
                for (d,flags) in at.iter().enumerate() {
                    let requested=flags.iter().enumerate().filter_map(|(s,flags)|flags[*field].then_some(s)).collect::<Vec<_>>();
                    for group in requested.chunks(1<<largest.ilog2()) {
                        let count=group.len().next_power_of_two();
                        let padded=group.iter().copied().chain(std::iter::repeat_n(*group.last().expect("nonempty chunk"),count-group.len()))
                            .collect::<Vec<_>>();
                        let lists=padded.iter().map(|&s|vec![s]).collect::<Vec<_>>();
                        let call=base.picked_slots(d,&lists,Some((&held_call,*field)));
                        let conditions=padded.iter().map(|&s|
                            picked_evidence(&condition[d],vec![condition[d].fields[s].clone()],&[s])).collect::<Vec<_>>();
                        let mut evidence=conditions.clone();
                        for row in &mut evidence {row.fields[0][*field]=FieldEvidence::Hidden;}
                        let (z,p,a)=call.log_posteriors_between(&evidence,&conditions,Some(bounds(d,&padded)),Some(&self.transfer));
                        checks.push(z);
                        let target=int(group.iter().map(|&s|(d*slots+s) as i32).collect(),[group.len()],&device);
                        *relation=relation.clone().select_assign(0,target.clone(),p.reshape([count,r]).slice([0..group.len()]),IndexingUpdateOp::Assign);
                        for (out,mass) in aliases.iter_mut().zip(a) {
                            let [_,_,t,c]=mass.dims();
                            *out=out.clone().select_assign(0,target.clone(),mass.reshape([count,t*c]).slice([0..group.len()]),IndexingUpdateOp::Assign);
                        }
                    }
                }
            }
            if host(Tensor::cat(checks,0)).iter().any(|mass|!mass.is_finite()){
                return Err("held evidence has zero mass".into());
            }
        }
        Ok(laws.into_iter().map(|(field,relation,aliases)|{
            let aliases=std::array::from_fn(|f|{let [_,_,t,c]=base.byte_log_probabilities[f].dims();aliases[f].clone().reshape([documents,slots,t,c])});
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
        use crate::chain_kernels::{add_messages,log_total,positive_slot,weigh};
        let plain_call=self.without_autodiff();
        let condition=plain_call.compact_evidence(condition);
        let pass=ConditionPass::new(plain_call.conditioned_bytes(&condition),&condition,&condition);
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
        let bytes=plain_call.byte_log_probabilities.iter().map(|p|p.dims()[2..].iter().product::<usize>()).sum::<usize>();
        let tables=plain_call.tables.iter().map(|t|t.dims()[1..].iter().product::<usize>()).sum::<usize>();
        let available=Self::HELD_ROW_ELEMENTS.saturating_sub(tables);
        let per_row=bytes+query_edge_elements(&pass.transfer,gate_edges,states,!laws.is_empty());
        let gated_row=groups*states;
        let size=1<<(available/per_row.max(1)).min(GATED_ELEMENTS/gated_row.max(1)).max(1).ilog2();
        let own=&condition[document];
        let one=|fields:Vec<[FieldEvidence;CHAIN_FIELDS]>,at:&[usize]|picked_evidence(own,fields,at);
        // Per contraction, each row's query (None for a repeat) and the rows' slot masses and message scales.
        let (mut order,mut parts)=(Vec::new(),Vec::new());
        for (chunk,start) in queries.chunks(size).zip((0..).step_by(size)) {
            let n=chunk.len().next_power_of_two();
            let padded=chunk.iter().chain(std::iter::repeat_n(chunk.last().expect("chunks are nonempty"),n-chunk.len())).collect::<Vec<_>>();
            let at=padded.iter().map(|query|query.slot).collect::<Vec<_>>();
            let condition=[one(padded.iter().map(|query|query.condition.clone()).collect(),&at)];
            let evidence=[one(padded.iter().map(|query|query.evidence.clone()).collect(),&at)];
            let call=plain_call.picked_slots(document,&[at.clone()],None).conditioned_bytes(&condition);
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
                let (positive,_)=positive_slot(stack.as_ref(),entry.clone(),&gated,
                    |field|inputs.leaves[field].clone().reshape([n,states]).select(0,index.clone()),false);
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
            let (_,relation,_)=call.log_posteriors_between(&evidence,&conditions,Some(boundary),Some(&pass.transfer));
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
        let EvidencePosterior {log_evidence,log_relation,log_aliases,..}=posterior.clone();
        let relation=log_relation.exp();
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

    fn proposal_event(&self,d:usize,s:usize,f:usize,sample:&DocumentSample)->FieldEvidence {
        let token=sample.facts[s][f];
        if f==RELATION {return FieldEvidence::Values(vec![token]);}
        if token==self.physical_endpoint_width() {return FieldEvidence::Values(vec![self.potentials[f].dims()[2]]);}
        let point=sample.endpoints[s][f-1];
        if let Some(source)=&self.query_source {
            let doc=&self.documents[d];let tokens=&source.tokens[doc.row];
            if let Some(metadata)=tokens.get(point.token).and_then(Option::as_ref) {
                let raw=metadata.start+point.byte_offset;
                return FieldEvidence::EndpointValues(tokens.iter().enumerate().filter_map(|(token,t)| {
                    let t=t.as_ref()?;let byte_offset=raw.checked_sub(t.start)?;
                    if t.document!=doc.source_document||t.valid_offsets.binary_search(&byte_offset).is_err(){return None;}
                    let point=PointerEndpoint{token,byte_offset};
                    self.endpoint_layout.as_ref().map_or(Some(point),|layout|layout.point(d,point))
                }).collect());
            }
        }
        FieldEvidence::EndpointValues(self.endpoint_layout.as_ref().map_or(Some(point),|layout|layout.point(d,point)).into_iter().collect())
    }

    fn proposal_log_probability(&self,posterior:&HostPosterior,d:usize,s:usize,f:usize,event:&FieldEvidence)->f64 {
        let row=d*self.dims().1+s;
        match event {
            FieldEvidence::Values(v)=>{
                let index=if f==RELATION {v[0]}else{self.no_relation};
                posterior.log_relation[row*self.potentials[0].dims()[2]+index]
            }
            FieldEvidence::EndpointValues(points)=>{
                let [_,_,t,c]=self.byte_log_probabilities[f-1].dims();
                let logs=points.iter().map(|p|posterior.log_aliases[f-1][(row*t+p.token)*c+p.byte_offset]).collect::<Vec<_>>();
                let top=logs.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                if top==f64::NEG_INFINITY {top} else {top+logs.iter().map(|l|(l-top).exp()).sum::<f64>().ln()}
            }
            FieldEvidence::Hidden=>unreachable!("a proposal has a value"),
        }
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
        if let Some(source)=&self.query_source {
            let query=self.to_chain(held.byte_queries[f].clone().inner());
            call.byte_log_probabilities[f]=byte_log_law(query,source.source.clone(),source.outside.clone());
        }else{
            assert_eq!(self.byte_log_probabilities[f].dims()[3],1,"held byte queries need source metadata");
        }
        call
    }

    /// One source document's listed slot sets as independent chain rows.
    /// A shared table stays at batch width one. A held query reads only the
    /// changed field's potential and byte data from the held call.
    fn picked_slots(&self,document:usize,lists:&[Vec<usize>],held:Option<(&Self,usize)>)->Self {
        let device=self.gates.device();
        let (_,slots,_)=self.dims();
        let n=lists.len();
        let width=lists.iter().map(Vec::len).max().unwrap_or(0);
        let flat=int(lists.iter().flat_map(|list|(0..width).map(move |k|(document*slots+list[k.min(list.len()-1)]) as i32))
            .collect(),[n*width],&device);
        let pick3=|t:&Tensor<3>|{let [d,q,v]=t.dims();t.clone().reshape([d*q,v]).select(0,flat.clone()).reshape([n,width,v])};
        let pick4=|t:&Tensor<4>|{let [d,q,a,b]=t.dims();t.clone().reshape([d*q,a,b]).select(0,flat.clone()).reshape([n,width,a,b])};
        let pick5=|t:&Tensor<5>|{let [d,q,e,a,b]=t.dims();t.clone().reshape([d*q,e,a,b]).select(0,flat.clone()).reshape([n,width,e,a,b])};
        let source=|field|held.filter(|&(_,f)|f==field).map_or(self,|(call,_)|call);
        Self {
            documents:lists.iter().enumerate().map(|(row,list)|ChainDocument{row,source_document:self.documents[document].source_document,
                slots:(0..list.len()).collect()}).collect(),
            counts:lists.iter().map(Vec::len).collect(),
            potentials:std::array::from_fn(|f|pick3(&source(f).potentials[f])),
            tables:self.tables.each_ref().map(|t|t.clone().narrow(0,document,1)),
            gates:pick5(&self.gates),initial_gates:self.initial_gates.clone().narrow(0,document,1).expand([n,self.initial_gates.dims()[1]]),
            virtual_evidence:self.virtual_evidence.as_ref().map(|v|VirtualEvidence{values:v.values.each_ref().map(pick3),
                byte_factors:v.byte_factors.as_ref().map(|f| f.select(std::iter::repeat_n(document,n), pick3, pick4))}),
            log_initial:self.log_initial.clone(),log_transition:self.log_transition.clone(),role_log_transitions:self.role_log_transitions.clone(),
            groups:self.groups,no_relation:self.no_relation,rows:n,queries:width,temperature:self.temperature,
            byte_sums:self.byte_sums.as_ref().map(|_|std::array::from_fn(|f|pick3(&source(f+1).byte_sums.as_ref()
                .expect("matching held temperature")[f]))),
            byte_log_probabilities:std::array::from_fn(|f|pick4(&source(f+1).byte_log_probabilities[f])),
            query_source:None,endpoint_layout:None,
            endpoint_order:self.endpoint_order.as_ref().map(|order|order.subset(&vec![document;n])),
        }
    }

    /// Byte-law and shared table elements one pass takes together
    /// (`ConditionPass::left_out_canonical_marginals`, `slot_queries`).
    const HELD_ROW_ELEMENTS:usize=1<<26;

    /// Log probability of each proposed canonical event, including local EMPTY.
    pub fn proposal_log_probabilities(&self,pass:&ConditionPass,proposal:&ChainSample)->FieldLogProbabilities {
        let call=&pass.call;
        let mut confidence:Vec<_>=call.counts.iter().map(|&n|vec![[None;CHAIN_FIELDS];n]).collect();
        if call.dims().1==0{return confidence;}
        let law=pass.posterior();
        for field in 0..CHAIN_FIELDS {
            for (d,sample) in proposal.documents.iter().enumerate(){for s in 0..call.counts[d]{
                if pass.condition[d].fields[s][field]==FieldEvidence::Hidden{
                    let event=call.proposal_event(d,s,field,sample);
                    confidence[d][s][field]=Some(call.proposal_log_probability(law,d,s,field,&event));
                }
            }}
        }
        confidence
    }

    /// Log P(held value | all other observations) under the saved field law. Every
    /// replacement reuses the incoming and outgoing messages of that slot.
    pub fn held_log_probabilities(&self,pass:&ConditionPass,held:&HeldRows)->Result<FieldLogProbabilities,String> {
        let call=&pass.call;
        let mut scores:FieldLogProbabilities=call.counts.iter().map(|&n|vec![[None;CHAIN_FIELDS];n]).collect();
        let fields=(0..CHAIN_FIELDS).filter(|&field|held.held.iter().flatten().any(|flags|flags[field])).collect::<Vec<_>>();
        let variants=fields.iter().flat_map(|&field|{
            let held_call=call.held_field(held,field);
            let mut rest=pass.condition.clone();
            for (d,doc) in rest.iter_mut().enumerate(){for (s,fields) in doc.fields.iter_mut().enumerate(){
                if held.held[d][s][field]{fields[field]=FieldEvidence::Hidden;}
            }}
            [pass.inputs_at(&held_call,field,&pass.condition),pass.inputs_at(&held_call,field,&rest)]
        }).collect::<Vec<_>>();
        let masses=pass.replacement_partitions(&variants);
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
        let mut all=base.condition.clone();
        for (d,list) in candidates.iter().enumerate(){for at in list{
            all[d].fields[at.slot][at.field]=call.proposal_event(d,at.slot,at.field,&proposal.documents[d]);
        }}
        let joint=ConditionPass::new(call.clone(),&all,&base.condition);
        let log_z=host(joint.forward.log_evidence.clone());
        // Per candidate field, every candidate of it back at its condition: every variant's
        // partitions from one replacement pass.
        let fields=(0..CHAIN_FIELDS).filter(|&field|candidates.iter().flatten().any(|at|at.field==field)).collect::<Vec<_>>();
        let variants=fields.iter().map(|&field|{
            let mut rest=all.clone();
            for (d,list) in candidates.iter().enumerate(){for at in list.iter().filter(|at|at.field==field){
                rest[d].fields[at.slot][field]=base.condition[d].fields[at.slot][field].clone();
            }}
            joint.inputs_at(call,field,&rest)
        }).collect::<Vec<_>>();
        let denominators=joint.replacement_partitions(&variants);
        for (&field,denom) in fields.iter().zip(&denominators) {
            for (d,list) in candidates.iter().enumerate(){for (i,at) in list.iter().enumerate().filter(|(_,at)|at.field==field){
                let alone=call.proposal_log_probability(base.posterior(),d,at.slot,field,&all[d].fields[at.slot][field]);
                result[d][i]=(log_z[d]-denom[d*call.dims().1+at.slot]-alone).abs();
            }}
        }
        result
    }
}

/// Cached messages for exact FFBS through nonnegative tuple-exclusion programs.
struct ProgramMessages {out:Vec<f64>,segments:Vec<(Vec<f64>,Option<Vec<f64>>,Option<Vec<f64>>)>}
const SEGMENT_FIELDS: [&[usize];3]=[&[0],&[1,2],&[3,4]];

/// FFBS uses the same sampling procedure for ordinary and structured rows.
/// Add ordinary rows to the draw program only, leaving the sweep's layout alone.
fn add_plain_draw_rows(program:&mut SlotProgram,pass:&ConditionPass,slot:usize,documents:&[usize]) {
    let rows=program.sources.len();
    let device=pass.call.gates.device();
    let at=(documents.len()!=program.outputs)
        .then(||int(documents.iter().map(|&d|d as i32).collect(),[documents.len()],&device));
    program.sources.extend_from_slice(documents);
    program.gates.extend_from_slice(documents);
    program.targets.extend(documents.iter().map(|&d|vec![(d,1.0)]));
    for (segment,fields) in program.segments.iter_mut().zip(SEGMENT_FIELDS) {
        segment.owners.extend(rows..rows+documents.len());
        for (side,&field) in fields.iter().enumerate() {
            let leaf=pass.inputs.leaf(slot,field);
            let leaf=match &at {Some(at)=>leaf.select(0,at.clone()),None=>leaf};
            if segment.leaves.len()==side {
                segment.leaves.push(leaf);
                segment.specs.push(Vec::new());
            } else {
                segment.leaves[side]=Tensor::cat(vec![segment.leaves[side].clone(),leaf],0);
            }
            for &d in documents {
                let spec=match pass.condition[d].fields.get(slot).map(|fields|&fields[field]) {
                    Some(FieldEvidence::EndpointValues(points))=>{
                        program.endpoint_masks.push(points.clone());
                        Leaf::EndpointSet(d,program.endpoint_masks.len()-1)
                    }
                    _=>Leaf::Plain(d),
                };
                segment.specs[side].push((slot,spec));
            }
        }
    }
}

struct DrawBank {
    event: Vec<f64>,
    table: Vec<f64>,
    log_bytes: Option<Vec<f64>>,
    byte_sum: Option<Vec<f64>>,
    table_rows: usize,
}

fn sum_log_weights(weights: impl Iterator<Item = f64> + Clone) -> f64 {
    let shift = weights.clone().fold(f64::NEG_INFINITY, f64::max);
    if shift == f64::NEG_INFINITY {
        return shift;
    }
    shift + weights.map(|weight| (weight - shift).exp()).sum::<f64>().ln()
}

impl DrawBank {
    fn table(&self, document: usize, token: usize, state: usize, classes: usize, states: usize) -> f64 {
        let row = if self.table_rows == 1 { 0 } else { document };
        self.table[(row * classes + token) * states + state]
    }

    /// Draw within the one pair rectangle or exclusion that FFBS selected. Its
    /// token mass is the slot's endpoint potential times the restricted byte
    /// mass, divided by the full byte partition already in that potential.
    fn sample_restricted(
        &self,
        points: &[PointerEndpoint],
        except: bool,
        row: usize,
        classes: usize,
        bytes: usize,
        token_log_table: impl Fn(usize) -> f64,
        token_uniform: f64,
        byte_uniform: f64,
    ) -> (usize, usize) {
        let sorted;
        let points=if points.windows(2).all(|pair|pair[0]<pair[1]) {points} else {
            let mut kept=points.to_vec();
            kept.sort_unstable();
            kept.dedup();
            sorted=kept;
            sorted.as_slice()
        };
        let log_bytes = self.log_bytes.as_ref().expect("an endpoint has byte probabilities");
        let at = |token, byte| log_bytes[(row * classes + token) * bytes + byte];
        let token_score = |token, log_mass| {
            let index = row * classes + token;
            let byte_sum = self.byte_sum.as_ref().map_or(0.0, |sum| sum[index]);
            self.event[index] - byte_sum + log_mass + token_log_table(token)
        };
        if except {
            let allowed = |token, byte_offset| {
                if points.binary_search(&PointerEndpoint { token, byte_offset }).is_ok() {
                    f64::NEG_INFINITY
                } else {
                    at(token, byte_offset)
                }
            };
            let weights = (0..classes)
                .map(|token| token_score(token, sum_log_weights((0..bytes).map(|byte| allowed(token, byte)))))
                .collect::<Vec<_>>();
            let token = categorical(&weights, token_uniform);
            let byte = categorical_by(bytes, |byte| allowed(token, byte), byte_uniform);
            return (token, byte);
        }

        let tokens = points.chunk_by(|a, b| a.token == b.token).collect::<Vec<_>>();
        let weights = tokens.iter().map(|aliases| {
            let token = aliases[0].token;
            token_score(token, sum_log_weights(aliases.iter().map(|point| at(token, point.byte_offset))))
        }).collect::<Vec<_>>();
        let aliases = tokens[categorical(&weights, token_uniform)];
        let token = aliases[0].token;
        let byte = categorical_by(aliases.len(), |i| at(token, aliases[i].byte_offset), byte_uniform);
        (token, aliases[byte].byte_offset)
    }
}

struct GenericDraw {
    programs_with_plain_rows:Vec<Option<SlotProgram>>,
    messages:Vec<ProgramMessages>,out:Vec<f64>,positive:Vec<f64>,empty:Vec<f64>,
    log_weights:Vec<f64>,log_gates:Vec<f64>,log_normalisers:Vec<f64>,banks:[DrawBank;CHAIN_FIELDS],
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
        use crate::chain_kernels::{Segment,program_rows,slot_transfers};
        let (documents,slots,_)=self.dims();
        let banks=pass.banks.as_ref().expect("FFBS of live slots uses the pass’s conditioned banks");
        let padded=self.padded();
        let mut reads=HostReads::default();
        let draw_banks:[_;CHAIN_FIELDS]=std::array::from_fn(|f|{
            let (event,_)=self.leaf_event(&banks[f],&pass.condition,f,&padded);
            (reads.push(event),reads.push(banks[f].table.clone()),
                banks[f].byte_log_probabilities.as_ref().map(|v|reads.push(v.clone()/f64::from(self.temperature))),
                banks[f].byte_sum.as_ref().map(|sum|reads.push(sum.clone())),banks[f].table.dims()[0])
        });
        let log_message=|reads:&mut HostReads,message:(Tensor<2>,Tensor<1>)|reads.push(log_masses(message));
        let normalisers=pass.forward.log_normalisers.clone();
        let transfers=slot_transfers(&pass.inputs,&pass.transfer,normalisers.clone());
        let mut programs_with_plain_rows=Vec::with_capacity(slots);
        let mut messages=Vec::with_capacity(slots);
        for slot in 0..slots {
            let source=pass.inputs.programs[slot].as_ref();
            let with_plain=match source {
                Some(program) if program.plain_documents.is_empty()=>None,
                Some(program)=>{
                    let mut draw=program.clone();
                    let plain=std::mem::take(&mut draw.plain_documents);
                    add_plain_draw_rows(&mut draw,pass,slot,&plain);
                    Some(draw)
                }
                None=>{
                    let mut draw=SlotProgram {sources:Vec::new(),gates:Vec::new(),targets:Vec::new(),
                        outputs:documents,masks:Vec::new(),endpoint_masks:Vec::new(),plain_documents:Vec::new(),
                        segments:std::array::from_fn(|_|Segment{owners:Vec::new(),leaves:Vec::new(),specs:Vec::new()})};
                    add_plain_draw_rows(&mut draw,pass,slot,&(0..documents).collect::<Vec<_>>());
                    Some(draw)
                }
            };
            if source.is_none() {
                // Plain slots already have their forward α messages in `pass.forward.alpha[slot]`;
                // reuse them directly with `weigh` instead of re-running 4 transition GEMMs.
                let alpha = &pass.forward.alpha[slot];
                let after: [(Tensor<2>, Tensor<1>); 5] = std::array::from_fn(|f| {
                    crate::chain_kernels::weigh(alpha[f].0.clone(), alpha[f].1.clone(), pass.inputs.leaf(slot, f))
                });
                let out = log_message(&mut reads, after[4].clone());
                let segments = vec![
                    (log_message(&mut reads, alpha[0].clone()), Some(log_message(&mut reads, after[0].clone())), None),
                    (log_message(&mut reads, after[0].clone()), Some(log_message(&mut reads, after[1].clone())), Some(log_message(&mut reads, after[2].clone()))),
                    (log_message(&mut reads, after[2].clone()), Some(log_message(&mut reads, after[3].clone())), Some(log_message(&mut reads, after[4].clone()))),
                ];
                messages.push((out, segments));
            } else {
                let gated=transfers(slot);let mut tape=Vec::new();
                let input=&pass.forward.relation_entry[slot];
                let program=with_plain.as_ref().or(source).expect("a draw has a slot program");
                let out=program_rows(program,input.0.clone(),input.1.clone(),&gated,Some(&mut tape));
                let out=log_message(&mut reads,out);
                let segments=tape.into_iter().map(|t|(log_message(&mut reads,t.before),t.first.map(|m|log_message(&mut reads,m)),
                    t.second.map(|m|log_message(&mut reads,m)))).collect::<Vec<_>>();
                messages.push((out,segments));
            }
            programs_with_plain_rows.push(with_plain);
        }
        let stack=|reads:&mut HostReads,messages:&Vec<(Tensor<2>,Tensor<1>)>|reads.push(Tensor::<2>::stack::<3>(messages.iter().cloned().map(log_masses).collect(),1));
        let empty=reads.push(Tensor::<2>::stack::<3>(pass.forward.relation_entry.iter().enumerate().map(|(slot,message)|log_masses(message.clone())+pass.inputs.empty(slot)).collect(),1));
        let (out,positive)=(stack(&mut reads,&pass.forward.out),stack(&mut reads,&pass.forward.positive));
        let weights=match &self.role_log_transitions {
            Some(weights)=>reads.push(weights.clone()),
            None=>reads.push(self.log_transition.clone()),
        };
        let (gates,normalisers)=(reads.push(self.gates.clone()),reads.push(normalisers));
        let mut values=reads.read();
        GenericDraw {programs_with_plain_rows,
            messages:messages.into_iter().map(|(out,segments)|ProgramMessages{out:values.take(out),segments:segments.into_iter()
                .map(|(before,first,second)|(values.take(before),first.map(|i|values.take(i)),second.map(|i|values.take(i)))).collect()}).collect(),
            out:values.take(out),positive:values.take(positive),empty:values.take(empty),
            banks:draw_banks.map(|(event,table,log_bytes,byte_sum,table_rows)|DrawBank{
                event:values.take(event),table:values.take(table),log_bytes:log_bytes.map(|i|values.take(i)),
                byte_sum:byte_sum.map(|i|values.take(i)),table_rows,
            }),
            log_weights:values.take(weights),log_gates:values.take(gates),log_normalisers:values.take(normalisers)}
    }

    /// FFBS through the disjoint nonnegative rows of an arbitrary slot program.
    pub fn sample(&self,pass:&ConditionPass,uniforms:&ChainUniforms)->ChainSample {
        let call=&pass.call;let (documents,slots,states)=call.dims();
        assert_eq!(uniforms.documents.len(),documents);
        if slots==0{return ChainSample {documents:(0..documents).map(|_|DocumentSample{count:0,facts:vec![],endpoints:vec![]}).collect()};}
        let cache=pass.generic_draw.get_or_init(||call.generic_draw(pass));let groups=call.groups;let width=states/groups;
        let gate_edges=call.gates.dims()[2];
        let edges=pass.transfer.edge_count(gate_edges);
        let transfer=|d:usize,slot:usize,edge:usize,from:usize,to:usize| {
            let row=d*slots+slot;
            let normaliser=cache.log_normalisers[(row*edges+if edges==1 {0}else{edge})*states+from];
            if normaliser==f64::NEG_INFINITY {return f64::NEG_INFINITY;}
            let weight_edge=if call.role_log_transitions.is_some() {edge}else{0};
            let gate_edge=if gate_edges==1 {0}else{edge};
            cache.log_weights[(weight_edge*states+from)*states+to]
                +cache.log_gates[((row*gate_edges+gate_edge)*groups+from/width)*groups+to/width]-normaliser
        };
        let mut draws=Vec::with_capacity(documents);
        for d in 0..documents {
            let count=call.counts[d];let u=&uniforms.documents[d];assert!(u.len()>=1+24*count);
            let inactive=crate::pointer::PointerEndpoint {token:call.physical_endpoint_width(),byte_offset:0};
            let mut facts=vec![[call.no_relation,inactive.token,inactive.token,inactive.token,inactive.token];count];
            let mut endpoints=vec![[inactive;4];count];
            if count==0 {draws.push(DocumentSample {count:0,facts,endpoints});continue;}
            let mut state=categorical_by(states,|z|cache.out[(d*slots+count-1)*states+z],u[0]);
            for slot in (0..count).rev() {
                let mut cursor=1+24*slot;let mut next=||{let value=u[cursor];cursor+=1;value};
                let at=(d*slots+slot)*states+state;
                let empty=categorical(&[cache.positive[at],cache.empty[at]],next())==1;
                if !empty {
                    let program=cache.programs_with_plain_rows[slot].as_ref().or(pass.inputs.programs[slot].as_ref())
                        .expect("a draw has a slot program");
                    let tape=&cache.messages[slot];
                    let row=categorical_by(program.targets.len(),|row|{
                        let weight:f32=program.targets[row].iter().filter(|(target,_)|*target==d)
                            .map(|(_,sign)|{assert!(*sign>=0.0);*sign}).sum();
                        tape.out[row*states+state]+f64::from(weight).ln()
                    },next());
                    for segment_index in (0..3).rev() {
                        let segment=&program.segments[segment_index];let (before,first,second)=&tape.segments[segment_index];
                        let first=first.as_ref().expect("sampled positive row has entries");let after=second.as_ref().unwrap_or(first);
                        let entry=categorical_by(segment.owners.len(),|entry|if segment.owners[entry]==row {after[entry*states+state]}else{f64::NEG_INFINITY},next());
                        let last_state=state;
                        let gate_document=program.gates[row];
                        let first_state=if segment.leaves.len()==2 {
                            categorical_by(states,|z|first[entry*states+z]+transfer(gate_document,slot,2*segment_index,z,last_state),next())
                        }else{last_state};
                        let fields=SEGMENT_FIELDS[segment_index];
                        for (side,&field) in fields.iter().enumerate() {
                            let state=if side==0 {first_state}else{last_state};
                            let (_,spec)=segment.specs[side][entry];
                            let (token,byte)=match spec {
                                Leaf::EndpointValue(_,point)=>(point.token,point.byte_offset),
                                Leaf::Value(_,token)=>(token,0),
                                _=>{
                                    let bank=&cache.banks[field];
                                    let classes=call.potentials[field].dims()[2];
                                    let document=match spec {
                                        Leaf::Plain(owner)|Leaf::Except(owner,_)|Leaf::EndpointSet(owner,_)|Leaf::EndpointExcept(owner,_)=>owner,
                                        _=>unreachable!(),
                                    };
                                    let row=document*slots+slot;
                                    let table=|v|bank.table(document,v,state,classes,states);
                                    if let Leaf::EndpointSet(_,m)|Leaf::EndpointExcept(_,m)=spec {
                                        let bytes=call.byte_log_probabilities[field-1].dims()[3];
                                        bank.sample_restricted(&program.endpoint_masks[m],matches!(spec,Leaf::EndpointExcept(..)),
                                            row,classes,bytes,table,next(),next())
                                    } else {
                                        let token=categorical_by(classes,|v|{
                                            if let Leaf::Except(_,m)=spec {if program.masks[m].contains(&v){return f64::NEG_INFINITY;}}
                                            bank.event[row*classes+v]+table(v)
                                        },next());
                                        let byte=if field==RELATION{0}else{
                                            let c=call.byte_log_probabilities[field-1].dims()[3];
                                            let i=(row*classes+token)*c;
                                            categorical(&bank.log_bytes.as_ref().unwrap()[i..i+c],next())
                                        };
                                        (token,byte)
                                    }
                                }
                            };
                            let token=if field==RELATION {token}else{
                                call.endpoint_layout.as_ref().map_or(token,|layout|layout.physical_token(d,token))
                            };
                            facts[slot][field]=token;
                            if field!=RELATION {endpoints[slot][field-1]=PointerEndpoint{token,byte_offset:byte};}
                        }
                        state=if segment_index>0 {
                            categorical_by(states,|z|before[row*states+z]+transfer(gate_document,slot,2*segment_index-1,z,first_state),next())
                        }else{first_state};
                    }
                }
                if slot>0 {state=categorical_by(states,|z|cache.out[(d*slots+slot-1)*states+z]+transfer(d,slot,0,z,state),next());}
            }
            draws.push(DocumentSample {count:facts.iter().filter(|fact|fact[0]!=call.no_relation).count(),facts,endpoints});
        }
        ChainSample {documents:draws}
    }
}

#[cfg(test)]
#[path = "chain_queries_tests.rs"]
mod tests;
