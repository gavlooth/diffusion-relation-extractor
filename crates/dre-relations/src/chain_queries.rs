//! Queries of the same local-EMPTY joint used by the likelihood. Positive
//! endpoints are exact (token, byte) aliases; canonical events sum aliases.
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use std::cell::OnceCell;
use crate::chain_circuit::*;
use crate::chain_kernels::{ChainInputs, Forward, Transfer, forward, safe_log, Leaf, SlotProgram};
use crate::field_state::FieldReference;
use crate::pointer::PointerEndpoint;
use crate::plan::{boolean,int};

/// The filtered law for one condition. Both FFBS and posterior queries read
/// the identical conditioned byte and token banks. Repeated draws reuse the tape.
pub struct ConditionPass {
    condition: Vec<ChainEvidence>,
    call: ChainCall,
    inputs: ChainInputs,
    transfer: Transfer,
    forward: Forward,
    generic_draw: OnceCell<GenericDraw>,
    posterior: OnceCell<HostPosterior>,
    right: OnceCell<Vec<(Tensor<2>,Tensor<1>)>>,
}

/// The posterior of one evidence list under itself (`ChainCall::evidence_posterior`): its log
/// evidence per document and the relation and alias laws in head layout.
#[derive(Clone,Debug)]
pub struct EvidencePosterior {
    evidence:Vec<ChainEvidence>,log_evidence:Tensor<1>,relation:Tensor<3>,aliases:[Tensor<4>;4],
}
impl EvidencePosterior {
    pub fn evidence(&self)->&[ChainEvidence] {&self.evidence}
}

struct HostPosterior {
    relation: Vec<f64>,
    aliases: [Vec<f64>;4],
}
/// Elements of the gated transitions one pass may build (rows × S²: `chain_gated::gated_product`
/// forms one S×S matrix per row): 2^26 f32, 256 MiB, far below the 2^32 elements past which a
/// kernel needs 64-bit addressing (CubeCL 0.11.1 panics in `FastDivmod::register` there).
const GATED_ELEMENTS:usize=1<<26;

fn host<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    dre_core::profile::host_readback("chain_queries", || tensor.into_data().convert::<f32>().try_into_vec::<f32>().expect("f32 host copy"))
        .into_iter().map(f64::from).collect()
}

impl ConditionPass {
    fn new(call:ChainCall,evidence:&[ChainEvidence],condition:&[ChainEvidence])->Self {
        let intrinsic=call.intrinsic();let transfer=call.transfer(&intrinsic);
        let inputs=call.inputs(evidence,condition);let forward=forward(&inputs,&intrinsic,&transfer,true);
        Self {call,inputs,transfer,forward,condition:condition.to_vec(),generic_draw:OnceCell::new(),
            posterior:OnceCell::new(),right:OnceCell::new()}
    }

    /// Contract each replacement slot against its original prefix and suffix.
    /// Other slots' replacements never enter its leave-one-out partition, so the plain slots
    /// are contracted together as rows of one pass (slot-major), as many per pass as keep the
    /// pass's gated transitions (rows × S² elements) within `GATED_ELEMENTS`; program slots
    /// one at a time.
    fn replacement_partitions(&self,inputs:ChainInputs)->Vec<f64>{
        use crate::chain_kernels::{add_messages,backward,Layout,renormalise,slot_program,weigh};
        let right=self.right.get_or_init(||backward(&self.inputs,&self.call.intrinsic(),&self.transfer,&self.forward,None).empty_beta);
        let (d,q,states)=self.call.dims();
        if q==0 {return Vec::new();}
        let device=self.call.gates.device();
        let close=|(x,scale):(Tensor<2>,Tensor<1>),b:Tensor<2>,bs:Tensor<1>|{let rows=x.dims()[0];safe_log((x*b).sum_dim(1)).reshape([rows])+scale+bs};
        let (plain,programs):(Vec<usize>,Vec<usize>)=(0..q).partition(|&s|inputs.programs[s].is_none());
        let mut masses=Vec::new();
        let per_pass=(GATED_ELEMENTS/(d*states*states).max(1)).max(1);
        for chunk in plain.chunks(per_pass) {
            let n=chunk.len();
            let index=int(chunk.iter().map(|&s|s as i32).collect(),[n],&device);
            let rows=|t:&Tensor<3>|{let width=t.dims()[2];t.clone().select(1,index.clone()).swap_dims(0,1).reshape([n*d,width])};
            let groups=self.transfer.groups;
            let gates=inputs.gates.clone().select(1,index.clone()).swap_dims(0,1).reshape([n*d,groups,groups]);
            let gated=self.transfer.gated(gates.clone(),self.transfer.normaliser(gates));
            let layout=Layout::own(n*d);
            let cat=|parts:Vec<Tensor<2>>|Tensor::cat(parts,0);
            let cat1=|parts:Vec<Tensor<1>>|Tensor::cat(parts,0);
            let entry=(cat(chunk.iter().map(|&s|self.forward.relation_entry[s].0.clone()).collect()),
                cat1(chunk.iter().map(|&s|self.forward.relation_entry[s].1.clone()).collect()));
            let mut p=entry.clone();
            for f in 0..CHAIN_FIELDS {
                p=weigh(p.0,p.1,rows(&inputs.leaves[f]));
                if f+1<CHAIN_FIELDS {p=renormalise(gated.forward(p.0,&layout),p.1);}
            }
            let x=add_messages(p,weigh(entry.0,entry.1,rows(&inputs.empty)));
            let b=cat(chunk.iter().map(|&s|right[s].0.clone()).collect());
            let bs=cat1(chunk.iter().map(|&s|right[s].1.clone()).collect());
            masses.push(close(x,b,bs).reshape([n,d]));
        }
        if !programs.is_empty() {
            masses.push(Tensor::stack::<2>(programs.iter().map(|&s|{
                let g=inputs.gate(s);let gated=self.transfer.gated(g.clone(),self.transfer.normaliser(g));
                let (entry,scale)=&self.forward.relation_entry[s];
                let program=inputs.programs[s].as_ref().expect("a program slot");
                let positive=slot_program(program,entry.clone(),scale.clone(),&gated);
                let x=add_messages(positive,weigh(entry.clone(),scale.clone(),inputs.empty(s)));
                close(x,right[s].0.clone(),right[s].1.clone())
            }).collect(),0));
        }
        // Rows are the plain slots, then the program slots: back to slot order.
        let order=plain.iter().chain(&programs).copied().collect::<Vec<_>>();
        let mut inverse=vec![0;q];
        for (row,&s) in order.iter().enumerate() {inverse[s]=row as i32;}
        let masses=Tensor::cat(masses,0);
        let masses=if order.iter().copied().eq(0..q) {masses} else {masses.select(0,int(inverse,[q],&device))};
        host(masses.swap_dims(0,1))
    }

    fn posterior(&self)->&HostPosterior {
        self.posterior.get_or_init(||{
            let (_,relation,aliases)=self.call.posterior_aliases(&self.condition,&self.condition);
            HostPosterior {relation:host(relation),aliases:aliases.map(host)}
        })
    }
}

/// Inverse CDF of unnormalised log weights; the last positive class absorbs roundoff.
fn categorical(log_weights: &[f64], uniform: f64) -> usize {
    categorical_by(log_weights.len(),|i|log_weights[i],uniform)
}

fn categorical_by(count:usize,weight:impl Fn(usize)->f64,uniform:f64)->usize{
    let shift=(0..count).map(&weight).fold(f64::NEG_INFINITY,f64::max);
    let total=shift+(0..count).map(|i|(weight(i)-shift).exp()).sum::<f64>().ln();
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
        let call=self.without_autodiff().conditioned_bytes(condition);
        ConditionPass::new(call,condition,condition)
    }

    /// Physical-layout positive alias laws and the EMPTY/positive relation law.
    fn raw_marginals(&self,evidence:&[ChainEvidence],condition:&[ChainEvidence])
        ->(Tensor<1>,Tensor<3>,[Tensor<4>;4]){
        let (d,q,_)=self.dims();
        if q==0 {
            let device=self.gates.device();
            return (Tensor::zeros([d],&device),Tensor::zeros([self.rows,self.queries,self.potentials[0].dims()[2]],&device),
                self.byte_log_probabilities.each_ref().map(|v|{let [_,_,t,c]=v.dims();Tensor::zeros([self.rows,self.queries,t,c],&device)}));
        }
        let (log_z,relation,aliases)=self.posterior_aliases(evidence,condition);
        (log_z,self.to_rows(relation),aliases.map(|p|{let [_,_,t,c]=p.dims();
            self.to_rows(p.reshape([d,q,t*c])).reshape([self.rows,self.queries,t,c])}))
    }

    pub fn marginals(&self,condition:&[ChainEvidence])->FieldMarginals {
        self.field_marginals(&self.evidence_posterior(condition))
    }

    /// The posterior of one evidence list under itself, on the plain device: one forward and
    /// backward sweep that both `field_marginals` and `canonical_marginals` read.
    pub fn evidence_posterior(&self,evidence:&[ChainEvidence])->EvidencePosterior {
        let (log_evidence,relation,aliases)=self.without_autodiff().raw_marginals(evidence,evidence);
        EvidencePosterior {evidence:evidence.to_vec(),log_evidence,relation,aliases}
    }

    pub fn field_marginals(&self,posterior:&EvidencePosterior)->FieldMarginals {
        let EvidencePosterior {log_evidence,relation,aliases,..}=posterior.clone();
        if self.queries==0 {
            let device=relation.device();
            return FieldMarginals {relation,endpoints:aliases.map(|p|Tensor::zeros([self.rows,0,p.dims()[2]+1],&device)),
                empty:Tensor::zeros([self.rows,0],&device),log_evidence};
        }
        let empty=relation.clone().slice([0..self.rows,0..self.queries,self.no_relation..self.no_relation+1]);
        let endpoints=aliases.map(|p| {let [r,q,t,_]=p.dims();
            Tensor::cat(vec![p.sum_dim(3).reshape([r,q,t]),empty.clone()],2)});
        FieldMarginals {relation,endpoints,empty:empty.reshape([self.rows,self.queries]),log_evidence}
    }

    /// The four complete endpoint laws (raw boundaries, positive NONE, inactive).
    pub fn canonical_endpoint_marginals(&self,evidence:&[ChainEvidence],reference:&FieldReference)
        ->Result<[Tensor<3>;4],String>{
        Ok(self.canonical_field_marginals(evidence,reference)?.endpoints)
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
        self.project_canonical(posterior.relation.clone(),posterior.aliases.clone(),reference)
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

    fn project_canonical(&self,relation:Tensor<3>,aliases:[Tensor<4>;4],reference:&FieldReference)
        ->Result<CanonicalFieldMarginals,String>{
        let inactive=if self.queries==0 {Tensor::zeros([self.rows,0,1],&relation.device())}else{
            relation.clone().slice([0..self.rows,0..self.queries,self.no_relation..self.no_relation+1])
        };
        let [a,b,c,d]=aliases.each_ref().map(|p|reference.canonical_mass(p.clone(),inactive.clone()));
        Ok(CanonicalFieldMarginals {relation,aliases,endpoints:[a?,b?,c?,d?]})
    }

    /// `[Dd,Qm,X]` per chain document back to the head's `[rows,queries,X]`; slots of
    /// no document stay zero.
    fn to_rows(&self, values: Tensor<3>) -> Tensor<3> {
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
        Tensor::<2>::zeros([self.rows * self.queries, classes], &device)
            .select_assign(0, int(target, [count], &device), picked, IndexingUpdateOp::Add)
            .reshape([self.rows, self.queries, classes])
    }

    fn proposal_event(&self,d:usize,s:usize,f:usize,sample:&DocumentSample)->FieldEvidence {
        let token=sample.facts[s][f];
        if f==RELATION||token==self.potentials[f].dims()[2] {return FieldEvidence::Values(vec![token]);}
        let point=sample.endpoints[s][f-1];
        if let Some(source)=&self.query_source {
            let doc=&self.documents[d];let tokens=&source.tokens[doc.row];
            if let Some(metadata)=tokens.get(point.token).and_then(Option::as_ref) {
                let raw=metadata.start+point.byte_offset;
                return FieldEvidence::EndpointValues(tokens.iter().enumerate().filter_map(|(token,t)| {
                    let t=t.as_ref()?;let byte_offset=raw.checked_sub(t.start)?;
                    (t.document==doc.source_document&&t.valid_offsets.binary_search(&byte_offset).is_ok())
                        .then_some(PointerEndpoint{token,byte_offset})
                }).collect());
            }
        }
        FieldEvidence::EndpointValues(vec![point])
    }

    fn proposal_log_probability(&self,posterior:&HostPosterior,d:usize,s:usize,f:usize,event:&FieldEvidence)->f64 {
        let row=d*self.dims().1+s;
        match event {
            FieldEvidence::Values(v)=>{
                let index=if f==RELATION {v[0]}else{self.no_relation};
                posterior.relation[row*self.potentials[0].dims()[2]+index].ln()
            }
            FieldEvidence::EndpointValues(points)=>{
                let [_,_,t,c]=self.byte_log_probabilities[f-1].dims();
                points.iter().map(|p|posterior.aliases[f-1][(row*t+p.token)*c+p.byte_offset]).sum::<f64>().ln()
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
        let mut potential=held.endpoints[f].clone().inner()/f64::from(self.temperature);
        if let Some(sums)=call.byte_sums.as_mut(){
            sums[f]=held.byte_sums.as_ref().expect("tempered held law requires byte sums")[f].clone().inner();
            potential=potential+sums[f].clone();
        }
        call.potentials[field]=self.to_chain(potential);
        if let Some(source)=&self.query_source {
            let log=byte_log_law(held.byte_queries[f].clone().inner(),source.source.clone(),source.outside.clone());
            let [r,q,t,c]=log.dims();let (d,s,_)=self.dims();
            call.byte_log_probabilities[f]=self.to_chain(log.reshape([r,q,t*c])).reshape([d,s,t,c]);
        }else{
            assert_eq!(self.byte_log_probabilities[f].dims()[3],1,"held byte queries need source metadata");
        }
        call
    }

    /// The picked documents' chain-layout tensors, one copy per pick, each copy alone in its
    /// own physical row with its slots in chain order (the likelihood's document layout); the
    /// head-layout byte sums are gathered to that layout. Each copy's law is its document's.
    fn picked_documents(&self,picks:&[usize])->Self {
        let device=self.gates.device();
        let index=int(picks.iter().map(|&d|d as i32).collect(),[picks.len()],&device);
        let pick3=|t:&Tensor<3>|t.clone().select(0,index.clone());
        let pick4=|t:&Tensor<4>|t.clone().select(0,index.clone());
        Self {
            documents:picks.iter().enumerate().map(|(row,&d)|ChainDocument{row,source_document:self.documents[d].source_document,
                slots:(0..self.counts[d]).collect()}).collect(),
            counts:picks.iter().map(|&d|self.counts[d]).collect(),
            potentials:self.potentials.each_ref().map(pick3),tables:self.tables.each_ref().map(pick3),
            gates:pick4(&self.gates),initial_gates:self.initial_gates.clone().select(0,index.clone()),
            virtual_evidence:self.virtual_evidence.as_ref().map(|v|VirtualEvidence{values:v.values.each_ref().map(pick3),
                end:pick3(&v.end),byte_factors:v.byte_factors.as_ref().map(|factors|factors.each_ref().map(pick4))}),
            log_initial:self.log_initial.clone(),log_transition:self.log_transition.clone(),
            groups:self.groups,no_relation:self.no_relation,rows:picks.len(),queries:self.dims().1,temperature:self.temperature,
            byte_sums:self.byte_sums.as_ref().map(|sums|sums.each_ref().map(|sum|pick3(&self.to_chain(sum.clone())))),
            byte_log_probabilities:self.byte_log_probabilities.each_ref().map(pick4),
            query_source:None,
        }
    }

    /// Byte-law elements of the held-row copies swept together (`left_out_canonical_marginals`).
    const HELD_SWEEP_ELEMENTS:usize=1<<26;

    /// The held-row conditional law at each requested row. Remove precisely one
    /// observation; keep paired-mention and tuple constraints in the posterior.
    /// Each requested row's posterior is its own document's law with that one row held, so the
    /// rows are swept together as copies of their documents (in groups bounded by memory).
    pub fn left_out_canonical_marginals(&self,condition:&[ChainEvidence],field:usize,at:&[Vec<bool>],held:&HeldRows,reference:&FieldReference)
        ->Result<CanonicalFieldMarginals,String>{
        let (base,relation,aliases)=self.left_out_laws(condition,field,at,held,Self::HELD_SWEEP_ELEMENTS)?;
        base.project_canonical(relation,aliases,reference)
    }

    /// The conditioned call and the held-row relation and alias laws, head layout, zero at rows
    /// not requested; at most `group_elements` byte-law elements of copies per sweep.
    fn left_out_laws(&self,condition:&[ChainEvidence],field:usize,at:&[Vec<bool>],held:&HeldRows,group_elements:usize)
        ->Result<(Self,Tensor<3>,[Tensor<4>;4]),String>{
        if field>=CHAIN_FIELDS||at.len()!=self.counts.len()||at.iter().zip(&self.counts).any(|(a,&n)|a.len()!=n){
            return Err("invalid held marginal row selection".into());
        }
        let base=self.without_autodiff().conditioned_bytes(condition);
        let held=base.held_field(held,field);
        let device=base.gates.device();let (_,slots,states)=base.dims();let r=base.potentials[0].dims()[2];
        let mut relation=Tensor::<2>::zeros([base.rows*base.queries,r],&device);
        let mut aliases=base.byte_log_probabilities.each_ref().map(|p|{let [_,_,t,c]=p.dims();Tensor::<2>::zeros([base.rows*base.queries,t*c],&device)});
        let queries=base.queries;
        let rows=base.documents.iter().enumerate().flat_map(|(d,doc)|doc.slots.iter().enumerate()
            .filter(move |&(s,_)|at[d][s]).map(move |(s,&q)|(d,s,doc.row*queries+q))).collect::<Vec<_>>();
        let per_copy=base.byte_log_probabilities.iter().map(|p|p.dims()[1..].iter().product::<usize>()).sum::<usize>().max(1);
        // Copy counts are powers of two (the last row repeated, its extra results unread), so a
        // document's calls meet few distinct shapes and their fused kernels are reused.
        // Copies per sweep are also capped by their gated transitions (copies × S²).
        let largest=(group_elements/per_copy).min(GATED_ELEMENTS/(states*states).max(1)).max(1);
        for group in rows.chunks(1<<largest.ilog2()) {
            let copies=group.len().next_power_of_two();
            let padded=group.iter().chain(std::iter::repeat_n(group.last().expect("chunks are nonempty"),copies-group.len()))
                .collect::<Vec<_>>();
            let picks=padded.iter().map(|&&(d,_,_)|d).collect::<Vec<_>>();
            let (mut call,held_copies)=(base.picked_documents(&picks),held.picked_documents(&picks));
            let at=boolean((0..copies*slots).map(|flat|padded[flat/slots].1==flat%slots).collect(),[copies,slots,1],&device);
            call.potentials[field]=call.potentials[field].clone().mask_where(at.clone().expand(call.potentials[field].dims()),held_copies.potentials[field].clone());
            if field!=RELATION {
                let f=field-1;
                let dims=call.byte_log_probabilities[f].dims();
                call.byte_log_probabilities[f]=call.byte_log_probabilities[f].clone()
                    .mask_where(at.clone().reshape([dims[0],dims[1],1,1]).expand(dims),held_copies.byte_log_probabilities[f].clone());
                if let (Some(sums),Some(held_sums))=(call.byte_sums.as_mut(),held_copies.byte_sums.as_ref()) {
                    sums[f]=sums[f].clone().mask_where(at.clone().expand(sums[f].dims()),held_sums[f].clone());
                }
            }
            let conditions=padded.iter().map(|&&(d,_,_)|condition[d].clone()).collect::<Vec<_>>();
            let mut evidence=conditions.clone();
            for (copy,&&(_,s,_)) in padded.iter().enumerate() {evidence[copy].fields[s][field]=FieldEvidence::Hidden;}
            let (z,p,a)=call.posterior_aliases(&evidence,&conditions);
            if host(z).iter().any(|mass|!mass.is_finite()){return Err("held evidence has zero mass".into());}
            let source=int(group.iter().enumerate().map(|(copy,&(_,s,_))|(copy*slots+s) as i32).collect(),[group.len()],&device);
            let target=int(group.iter().map(|&(_,_,target)|target as i32).collect(),[group.len()],&device);
            relation=relation.select_assign(0,target.clone(),p.reshape([copies*slots,r]).select(0,source.clone()),IndexingUpdateOp::Add);
            for (out,mass) in aliases.iter_mut().zip(a) {
                let [_,_,t,c]=mass.dims();
                *out=out.clone().select_assign(0,target.clone(),mass.reshape([copies*slots,t*c]).select(0,source.clone()),IndexingUpdateOp::Add);
            }
        }
        let aliases=std::array::from_fn(|f|{let [_,_,t,c]=base.byte_log_probabilities[f].dims();
            aliases[f].clone().reshape([base.rows,base.queries,t,c])});
        let relation=relation.reshape([base.rows,base.queries,r]);
        Ok((base,relation,aliases))
    }

    /// Confidence of the proposed canonical value and held-row leave-one-out
    /// of revealed predictions. Other slots' original messages are reused.
    pub fn scores(&self,pass:&ConditionPass,proposal:&ChainSample,held:&HeldRows)->CallScores {
        let call=&pass.call;
        let mut confidence:Vec<_>=call.counts.iter().map(|&n|vec![[None;CHAIN_FIELDS];n]).collect();
        let mut remask=confidence.clone();
        if call.dims().1==0{return CallScores{confidence,remask};}
        let law=pass.posterior();
        for field in 0..CHAIN_FIELDS {
            for (d,sample) in proposal.documents.iter().enumerate(){for s in 0..call.counts[d]{
                if pass.condition[d].fields[s][field]==FieldEvidence::Hidden{
                    let event=call.proposal_event(d,s,field,sample);
                    confidence[d][s][field]=Some(call.proposal_log_probability(law,d,s,field,&event));
                }
            }}
            if !held.held.iter().flatten().any(|flags|flags[field]){continue;}
            let held_call=call.held_field(held,field);
            let joint=pass.replacement_partitions(held_call.inputs(&pass.condition,&pass.condition));
            let mut rest=pass.condition.clone();
            for (d,doc) in rest.iter_mut().enumerate(){for (s,fields) in doc.fields.iter_mut().enumerate(){
                if held.held[d][s][field]{fields[field]=FieldEvidence::Hidden;}
            }}
            let other=pass.replacement_partitions(held_call.inputs(&rest,&pass.condition));
            for (d,doc) in remask.iter_mut().enumerate(){for (s,fields) in doc.iter_mut().enumerate(){
                if held.held[d][s][field] {let i=d*call.dims().1+s;fields[field]=Some(joint[i]-other[i]);}
            }}
        }
        CallScores{confidence,remask}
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
        for field in 0..CHAIN_FIELDS {
            if !candidates.iter().flatten().any(|at|at.field==field){continue;}
            let mut rest=all.clone();
            for (d,list) in candidates.iter().enumerate(){for at in list.iter().filter(|at|at.field==field){
                rest[d].fields[at.slot][field]=base.condition[d].fields[at.slot][field].clone();
            }}
            let denom=joint.replacement_partitions(call.inputs(&rest,&base.condition));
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
struct DrawBank {
    event: Vec<f64>,
    table: Vec<f64>,
    log_bytes: Option<Vec<f64>>,
}
type RestrictedKey=(usize,usize,usize,usize,bool); // slot, field, document, mask, complement
struct GenericDraw {
    programs:Vec<SlotProgram>,messages:Vec<ProgramMessages>,out:Vec<f64>,positive:Vec<f64>,empty:Vec<f64>,
    weights:Vec<f64>,gates:Vec<f64>,normalisers:Vec<f64>,banks:[DrawBank;CHAIN_FIELDS],
    restricted:std::collections::HashMap<RestrictedKey,(Vec<f64>,Vec<f64>)>,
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
        use crate::chain_kernels::{Segment,program_rows,endpoint_event};
        let (documents,slots,_)=self.dims();let groups=self.groups;
        let banks=self.banks(&pass.condition);
        let padded=self.padded();
        let mut reads=HostReads::default();
        let draw_banks:[_;CHAIN_FIELDS]=std::array::from_fn(|f|{
            let (event,_)=self.leaf_event(&banks[f],&pass.condition,f,&padded);
            (reads.push(event),reads.push(banks[f].table.clone()),
                banks[f].byte_log_probabilities.as_ref().map(|v|reads.push(v.clone()/f64::from(self.temperature))))
        });
        let mut restricted=std::collections::HashMap::new();
        let log_message=|reads:&mut HostReads,(x,s):(Tensor<2>,Tensor<1>)|{let d=s.dims()[0];reads.push(safe_log(x)+s.reshape([d,1]))};
        let normalisers=pass.transfer.normaliser(self.gates.clone().reshape([documents*slots,groups,groups]));
        let mut programs=Vec::with_capacity(slots);let mut messages=Vec::with_capacity(slots);
        for slot in 0..slots {
            let program=pass.inputs.programs[slot].clone().unwrap_or_else(||SlotProgram {
                sources:(0..documents).collect(),gates:(0..documents).collect(),targets:(0..documents).map(|d|vec![(d,1.0)]).collect(),outputs:documents,masks:Vec::new(),endpoint_masks:Vec::new(),
                segments:std::array::from_fn(|segment| {let fields:&[usize]=match segment {0=>&[0],1=>&[1,2],_=>&[3,4]};
                    Segment {owners:(0..documents).collect(),leaves:fields.iter().map(|&field|pass.inputs.leaf(slot,field)).collect(),
                        specs:fields.iter().map(|_|(0..documents).map(|d|(slot,Leaf::Plain(d))).collect()).collect()}
                })
            });
            for (segment,part) in program.segments.iter().enumerate(){for (side,specs) in part.specs.iter().enumerate(){
                let f=if segment==0 {RELATION}else{2*segment-1+side};
                for &(_,spec) in specs {
                    if let Leaf::EndpointSet(d,m)|Leaf::EndpointExcept(d,m)=spec {
                        let except=matches!(spec,Leaf::EndpointExcept(..));
                        restricted.entry((slot,f,d,m,except)).or_insert_with(||{
                            let (event,bytes)=endpoint_event(&banks[f],d,slot,&program.endpoint_masks[m],except);
                            (reads.push(event),reads.push(safe_log(bytes)))
                        });
                    }
                }
            }}
            // The flattened normalizer is document-major, not slot-major.
            let at=int((0..documents).map(|d|(d*slots+slot) as i32).collect(),[documents],&self.gates.device());
            let n=normalisers.clone().select(0,at);
            let gated=pass.transfer.gated(pass.inputs.gate(slot),n);let mut tape=Vec::new();
            let input=&pass.forward.relation_entry[slot];
            let out=program_rows(&program,input.0.clone(),input.1.clone(),&gated,Some(&mut tape));
            let out=log_message(&mut reads,out);
            let segments=tape.into_iter().map(|t|(log_message(&mut reads,t.before),t.first.map(|m|log_message(&mut reads,m)),
                t.second.map(|m|log_message(&mut reads,m)))).collect::<Vec<_>>();
            messages.push((out,segments));
            programs.push(program);
        }
        let stack=|reads:&mut HostReads,messages:&Vec<(Tensor<2>,Tensor<1>)>|reads.push(Tensor::<2>::stack::<3>(messages.iter().map(|(x,s)|safe_log(x.clone())+s.clone().reshape([documents,1])).collect(),1));
        let empty=reads.push(Tensor::<2>::stack::<3>(pass.forward.relation_entry.iter().enumerate().map(|(slot,(x,s))|safe_log(x.clone())+s.clone().reshape([documents,1])+pass.inputs.empty(slot)).collect(),1));
        let (out,positive)=(stack(&mut reads,&pass.forward.out),stack(&mut reads,&pass.forward.positive));
        let (weights,gates,normalisers)=(reads.push(self.log_transition.clone().exp()),reads.push(self.gates.clone()),reads.push(normalisers));
        let mut values=reads.read();
        GenericDraw {programs,
            messages:messages.into_iter().map(|(out,segments)|ProgramMessages{out:values.take(out),segments:segments.into_iter()
                .map(|(before,first,second)|(values.take(before),first.map(|i|values.take(i)),second.map(|i|values.take(i)))).collect()}).collect(),
            out:values.take(out),positive:values.take(positive),empty:values.take(empty),
            banks:draw_banks.map(|(event,table,log_bytes)|DrawBank{event:values.take(event),table:values.take(table),log_bytes:log_bytes.map(|i|values.take(i))}),
            restricted:restricted.into_iter().map(|(key,(event,bytes))|(key,(values.take(event),values.take(bytes)))).collect(),
            weights:values.take(weights),gates:values.take(gates),normalisers:values.take(normalisers)}
    }

    /// FFBS through the disjoint nonnegative rows of an arbitrary slot program.
    pub fn sample(&self,pass:&ConditionPass,uniforms:&ChainUniforms)->ChainSample {
        let call=&pass.call;let (documents,slots,states)=call.dims();
        assert_eq!(uniforms.documents.len(),documents);
        if slots==0{return ChainSample {documents:(0..documents).map(|_|DocumentSample{count:0,facts:vec![],endpoints:vec![]}).collect()};}
        let cache=pass.generic_draw.get_or_init(||call.generic_draw(pass));let groups=call.groups;let width=states/groups;
        let transfer=|d:usize,slot:usize,from:usize,to:usize|cache.weights[from*states+to]
            *cache.gates[((d*slots+slot)*groups+from/width)*groups+to/width]/cache.normalisers[(d*slots+slot)*states+from];
        let mut draws=Vec::with_capacity(documents);
        for d in 0..documents {
            let count=call.counts[d];let u=&uniforms.documents[d];assert!(u.len()>=1+24*count);
            let inactive=crate::pointer::PointerEndpoint {token:call.potentials[1].dims()[2],byte_offset:0};
            let mut facts=vec![[call.no_relation,inactive.token,inactive.token,inactive.token,inactive.token];count];
            let mut endpoints=vec![[inactive;4];count];
            if count==0 {draws.push(DocumentSample {count:0,facts,endpoints});continue;}
            let mut state=categorical_by(states,|z|cache.out[(d*slots+count-1)*states+z],u[0]);
            for slot in (0..count).rev() {
                let mut cursor=1+24*slot;let mut next=||{let value=u[cursor];cursor+=1;value};
                let at=(d*slots+slot)*states+state;
                let empty=categorical(&[cache.positive[at],cache.empty[at]],next())==1;
                if !empty {
                    let program=&cache.programs[slot];let tape=&cache.messages[slot];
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
                        let first_state=if segment.leaves.len()==2 {categorical_by(states,|z|first[entry*states+z]+transfer(d,slot,z,last_state).ln(),next())}else{last_state};
                        let fields:&[usize]=match segment_index {0=>&[0],1=>&[1,2],_=>&[3,4]};
                        for (side,&field) in fields.iter().enumerate() {
                            let state=if side==0 {first_state}else{last_state};
                            let (_,spec)=segment.specs[side][entry];
                            let (token,byte)=match spec {
                                Leaf::EndpointValue(_,point)=>(point.token,point.byte_offset),
                                Leaf::Value(_,token)=>(token,0),
                                _=>{
                                    let bank=&cache.banks[field];
                                    let classes=call.potentials[field].dims()[2];let row=d*slots+slot;
                                    let restricted=match spec {
                                        Leaf::EndpointSet(_,m)|Leaf::EndpointExcept(_,m)=>Some(&cache.restricted[
                                            &(slot,field,d,m,matches!(spec,Leaf::EndpointExcept(..)))]),
                                        _=>None,
                                    };
                                    let event=restricted.map_or_else(||&bank.event[row*classes..(row+1)*classes],|(event,_)|event.as_slice());
                                    let token=categorical_by(classes,|v|{
                                        if let Leaf::Except(_,m)=spec {if program.masks[m].contains(&v){return f64::NEG_INFINITY;}}
                                        event[v]+bank.table[(d*classes+v)*states+state]
                                    },next());
                                    let byte=if field==RELATION{0}else{
                                        let c=call.byte_log_probabilities[field-1].dims()[3];
                                        let bytes=restricted.map_or_else(||{
                                            let i=(row*classes+token)*c;&bank.log_bytes.as_ref().unwrap()[i..i+c]
                                        },|(_,bytes)|&bytes[token*c..(token+1)*c]);
                                        categorical(bytes,next())
                                    };
                                    (token,byte)
                                }
                            };
                            facts[slot][field]=token;
                            if field!=RELATION {endpoints[slot][field-1]=PointerEndpoint{token,byte_offset:byte};}
                        }
                        state=if segment_index>0 {categorical_by(states,|z|before[row*states+z]+transfer(d,slot,z,first_state).ln(),next())}else{first_state};
                    }
                }
                if slot>0 {state=categorical_by(states,|z|cache.out[(d*slots+slot-1)*states+z]+transfer(d,slot,z,state).ln(),next());}
            }
            draws.push(DocumentSample {count:facts.iter().filter(|fact|fact[0]!=call.no_relation).count(),facts,endpoints});
        }
        ChainSample {documents:draws}
    }
}

#[cfg(test)]
#[path = "chain_queries_tests.rs"]
mod tests;
