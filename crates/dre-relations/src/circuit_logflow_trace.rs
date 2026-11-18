//! Log-adjoint trace of the existing short-chain probability graph.
//!
//! Neural leaves are immutable inputs: their Eq.(10) normalizers stay in the
//! attached likelihood graph. Only intrinsic initial/transition occurrences are
//! targets. Contextual initial/root normalization is algebraically fused into
//! `rho`; each transition occurrence crosses exactly one Eq.(11) RowNorm.
use super::*;
use crate::circuit_logflow::{LogFlowGroups,cavity_reverse,logadd,logsum,reverse,scatter};
use std::sync::Arc;
#[path="circuit_logflow_api.rs"]
mod api;
pub use api::CountFlowSeeds;
#[cfg(test)]
#[path="circuit_logflow_tests.rs"]
mod tests;

type Node=usize;
enum Op {
    Constant,
    Add(Node),
    Product(Node,Node),
    Union(Node,Node),
    Reduce(Node),
    Expand(Node),
    Reshape(Node),
    Select(Node,usize,Tensor<1,Int>),
    Replace(Node,Node,Tensor<1,Int>),
    Cat(Vec<Node>),
    AliasUnion(Node,Tensor<1,Int>),
    Document(Node),
    Cavity(Node,Tensor<1,Int>),
    Step(Node,LogValue<3>,Arc<LogFlowGroups>),
    Initial(Node,Tensor<1,Int>),
}
struct Entry { value:LogValue<3>,op:Op,adjoint:[Option<Tensor<3>>;2] }
struct Trace<'a> {
    prepared:&'a PreparedSharedRoot,
    entries:Vec<Entry>,
    transition:LogValue<3>,
    normalizer:LogValue<3>,
    transition_log_probability:Tensor<3>,
    result:LogCircuitFlows,
}
impl<'a> Trace<'a> {
    fn new(prepared:&'a PreparedSharedRoot)->Self {
        let states=prepared.root.shape().2;let bank=prepared.tensor_event_bank();
        let transition=bank.transition.clone().inner();
        let normalizer=bank.transition_normalizer.clone().inner();
        let transition_log_probability=(transition.clone()-normalizer.clone()).value();
        Self {prepared,entries:Vec::new(),transition,normalizer,transition_log_probability,
            result:LogCircuitFlows::zero(&prepared.root.call.initial.high.clone().inner().device(),states)}
    }
    fn push(&mut self,value:LogValue<3>,op:Op)->Node {
        let id=self.entries.len();self.entries.push(Entry {value,op,adjoint:[None,None]});id
    }
    fn value(&self,node:Node)->LogValue<3> {self.entries[node].value.clone()}
    fn constant(&mut self,value:LogValue<3>)->Node {self.push(value.inner(),Op::Constant)}
    fn zero(&mut self,rows:usize,width:usize)->Node {
        let states=self.prepared.root.shape().2;
        self.constant(LogValue::from_tensor(Tensor::zeros([rows,width,states],&self.transition.device())))
    }
    fn add(&mut self,node:Node,constant:LogValue<3>)->Node {self.push(self.value(node)+constant.inner(),Op::Add(node))}
    fn product(&mut self,left:Node,right:Node)->Node {self.push(self.value(left)+self.value(right),Op::Product(left,right))}
    fn union(&mut self,left:Node,right:Node)->Node {self.push(log_add(self.value(left),self.value(right)),Op::Union(left,right))}
    fn reduce(&mut self,node:Node,dim:usize)->Node {self.push(self.value(node).logsumexp(dim),Op::Reduce(node))}
    fn expand(&mut self,node:Node,dims:[usize;3])->Node {
        let value=self.value(node);self.push(LogValue::new(value.high.expand(dims),value.low.expand(dims)),Op::Expand(node))
    }
    fn reshape(&mut self,node:Node,dims:[usize;3])->Node {self.push(self.value(node).reshape(dims),Op::Reshape(node))}
    fn select(&mut self,node:Node,indices:Tensor<1,Int>)->Node {self.select_axis(node,0,indices)}
    fn select_axis(&mut self,node:Node,dim:usize,indices:Tensor<1,Int>)->Node {
        self.push(self.value(node).select(dim,indices.clone()),Op::Select(node,dim,indices))
    }
    fn replace(&mut self,node:Node,event:Node,indices:Tensor<1,Int>)->Node {
        let base=self.value(node);let event_value=self.value(event);
        let value=LogValue::new(base.high.select_assign(0,indices.clone(),event_value.high,IndexingUpdateOp::Assign),
            base.low.select_assign(0,indices.clone(),event_value.low,IndexingUpdateOp::Assign));
        self.push(value,Op::Replace(node,event,indices))
    }
    fn cat(&mut self,nodes:Vec<Node>)->Node {
        self.push(LogValue::cat(nodes.iter().map(|&node|self.value(node)).collect(),0),Op::Cat(nodes))
    }
    /// Keep the original stable Select/LogValue::logsumexp/Cat forward tree.
    /// Only the pullback is partition-aware: each alias has exactly one group.
    fn alias_union(&mut self,node:Node,gold:&JointGoldEvents)->Node {
        let [rows,width,states]=self.value(node).dims();
        let mut sizes=vec![0usize;gold.groups];
        for &group in gold.host_group.iter() {sizes[group as usize]+=1;}
        // The existing CSR permutation is stable within each group. Count its
        // slice boundaries in one host pass, without downloading device offsets.
        let indices=gold.alias_indices.clone().inner();let input=self.value(node);
        let mut values=Vec::with_capacity(gold.groups);let mut first=0;
        for &size in &sizes {
            values.push(input.clone().select(0,indices.clone().slice([first..first+size])).logsumexp(0));
            first+=size;
        }
        let elements=2*rows as u64*width as u64*states as u64;
        // Structural dense alias-parent cell totals across BOTH independent
        // channels: neither GPU time nor a measured allocation/peak-memory count.
        dre_core::profile::phase_counts("circuit.logflow.alias_partition",&[
            ("alias_rows",rows as u64),("groups",gold.groups as u64),("width",width as u64),("states",states as u64),
            ("root_states",self.prepared.root.root_states() as u64),
            ("group_rows_min",sizes.iter().copied().min().unwrap_or(0) as u64),
            ("group_rows_max",sizes.iter().copied().max().unwrap_or(0) as u64),("channels",2),
            ("old_reverse_scatter_elements",elements*gold.groups as u64),
            ("old_reverse_logadd_elements",elements*gold.groups.saturating_sub(1) as u64),
            ("partition_reverse_parent_elements",elements)]);
        self.push(LogValue::cat(values,0),Op::AliasUnion(node,gold.group.clone().inner()))
    }
    fn document(&mut self,node:Node)->Node {
        let root=self.prepared.root.without_autodiff();let value=self.value(node);
        let impossible=value.high.clone().equal_elem(f32::NEG_INFINITY);
        let count=root.document_sum(LogValue::from_tensor(impossible.clone().float()));
        let result=root.document_sum(value.mask_fill(impossible,0.0)).mask_fill(count.high.greater_elem(0.5),f32::NEG_INFINITY);
        self.push(result,Op::Document(node))
    }
    fn cavity(&mut self,node:Node,owners:Tensor<1,Int>)->Node {
        let (batch,queries,_)=self.prepared.root.shape();let branches=self.prepared.root.root_states();let count=owners.dims()[0];
        let value=self.prepared.cavity.clone().inner().reshape([batch*queries,branches,1]).select(0,owners.clone());
        self.push(value.reshape([count,branches,1]),Op::Cavity(node,owners))
    }
    fn owner_groups(&self,owners:&Tensor<1,Int>)->Arc<LogFlowGroups> {
        Arc::new(LogFlowGroups::new(owners.clone().inner(),self.transition.dims()[0]))
    }
    fn step(&mut self,node:Node,emission:LogValue<3>,groups:Arc<LogFlowGroups>)->Node {
        let emission=emission.inner();let owner=groups.owners();
        #[cfg(any(test,feature="cpu-oracle"))]
        let cpu=self.transition.device()==Device::ndarray();
        #[cfg(not(any(test,feature="cpu-oracle")))]
        let cpu=false;
        if !cpu {let _=self.entries[node].value.packed();let _=emission.packed();}
        let message=self.value(node);
        let output=if cpu {
            let [rows,width,states]=message.dims();
            let transition=self.transition.clone().select(0,owner.clone()).reshape([rows,1,states,states]);
            let normalizer=self.normalizer.clone().select(0,owner.clone()).reshape([rows,1,states,1]);
            message_step_split(message,emission.clone(),
                LogValue::new(transition.high.expand([rows,width,states,states]),transition.low.expand([rows,width,states,states])),
                LogValue::new(normalizer.high.expand([rows,width,states,1]),normalizer.low.expand([rows,width,states,1])),true)
        }else {indexed_message_step_split(message,emission.clone(),owner.clone(),self.transition.clone(),self.normalizer.clone())};
        self.push(output,Op::Step(node,emission,groups))
    }
    fn initial(&mut self,node:Node,owners:Tensor<1,Int>)->Node {
        let rho=self.prepared.tensor_event_bank().rho.clone().inner().select(0,owners.clone());
        self.push((rho+self.value(node)).logsumexp(2),Op::Initial(node,owners))
    }
    fn seed(&mut self,node:Node,channel:usize,adjoint:Tensor<3>) {self.accumulate(node,channel,adjoint.inner());}
    fn accumulate(&mut self,node:Node,channel:usize,value:Tensor<3>) {
        let old=self.entries[node].adjoint[channel].take();
        self.entries[node].adjoint[channel]=Some(match old {Some(old)=>logadd(old,value),None=>value});
    }
    fn target_initial(&mut self,channel:usize,direct:Tensor<1>,normalizer:Tensor<1>) {
        if channel==0 {
            self.result.initial_positive=logadd(self.result.initial_positive.clone(),direct);
            self.result.initial_negative=logadd(self.result.initial_negative.clone(),normalizer);
        }else {
            self.result.initial_negative=logadd(self.result.initial_negative.clone(),direct);
            self.result.initial_positive=logadd(self.result.initial_positive.clone(),normalizer);
        }
    }
    fn target_transition(&mut self,channel:usize,direct:Tensor<3>) {
        let states=self.prepared.root.shape().2;
        let denominator=logsum(direct.clone(),2)+self.transition_log_probability.clone();
        let direct=logsum(direct,0).reshape([states,states]);
        let denominator=logsum(denominator,0).reshape([states,states]);
        if channel==0 {
            self.result.transition_positive=logadd(self.result.transition_positive.clone(),direct);
            self.result.transition_negative=logadd(self.result.transition_negative.clone(),denominator);
        }else {
            self.result.transition_negative=logadd(self.result.transition_negative.clone(),direct);
            self.result.transition_positive=logadd(self.result.transition_positive.clone(),denominator);
        }
    }
    fn posterior(input:LogValue<3>,output:LogValue<3>,adjoint:Tensor<3>)->Tensor<3> {
        let dims=input.dims();let absent=output.high.clone().equal_elem(f32::NEG_INFINITY);
        ((input-output.mask_fill(absent.clone(),0.0)).value()+adjoint.expand(dims))
            .mask_fill(absent.expand(dims),f32::NEG_INFINITY)
    }
    fn reverse_entry(&mut self,index:usize) {
            for channel in 0..2 {
                let Some(adjoint)=self.entries[index].adjoint[channel].take() else {continue;};
                let output=self.value(index);
                // Move no values out of the tape: both channels reuse the same
                // immutable forward statistics and exact structural support.
                match &self.entries[index].op {
                    Op::Constant=>{},
                    Op::Add(parent)=> {let parent=*parent;self.accumulate(parent,channel,adjoint);},
                    Op::Product(left,right)=> {
                        let (left,right)=(*left,*right);self.accumulate(left,channel,adjoint.clone());self.accumulate(right,channel,adjoint);
                    },
                    Op::Union(left,right)=> {
                        let (left,right)=(*left,*right);
                        let dl=Self::posterior(self.value(left),output.clone(),adjoint.clone());
                        let dr=Self::posterior(self.value(right),output,adjoint);
                        self.accumulate(left,channel,dl);self.accumulate(right,channel,dr);
                    },
                    Op::Reduce(parent)=> {
                        let parent=*parent;let input=self.value(parent);
                        self.accumulate(parent,channel,Self::posterior(input,output,adjoint));
                    },
                    Op::AliasUnion(parent,groups)=> {
                        let (parent,groups)=(*parent,groups.clone());
                        let output=output.select(0,groups.clone());let adjoint=adjoint.select(0,groups);
                        self.accumulate(parent,channel,Self::posterior(self.value(parent),output,adjoint));
                    },
                    Op::Expand(parent)=> {
                        let parent=*parent;let dims=self.value(parent).dims();let mut gradient=adjoint;
                        for dim in 0..3 {if dims[dim]==1&&gradient.dims()[dim]>1 {gradient=logsum(gradient,dim);}}
                        self.accumulate(parent,channel,gradient);
                    },
                    Op::Reshape(parent)=> {let parent=*parent;self.accumulate(parent,channel,adjoint.reshape(self.value(parent).dims()));},
                    Op::Select(parent,dim,indices)=> {
                        let (parent,dim,indices)=(*parent,*dim,indices.clone());
                        let adjoint=adjoint.swap_dims(0,dim);let [rows,width,states]=adjoint.dims();let count=self.value(parent).dims()[dim];
                        let gradient=scatter(adjoint.reshape([rows,width*states]),indices,count).reshape([count,width,states]).swap_dims(0,dim);
                        self.accumulate(parent,channel,gradient);
                    },
                    Op::Replace(parent,event,indices)=> {
                        let (parent,event,indices)=(*parent,*event,indices.clone());
                        let [count,width,states]=self.value(event).dims();
                        let replaced=adjoint.clone().select(0,indices.clone());
                        let retained=adjoint.select_assign(0,indices,Tensor::full([count,width,states],f32::NEG_INFINITY,&self.transition.device()),IndexingUpdateOp::Assign);
                        self.accumulate(parent,channel,retained);self.accumulate(event,channel,replaced);
                    },
                    Op::Cat(nodes)=> {
                        let nodes=nodes.clone();let mut first=0;
                        for node in nodes {let rows=self.value(node).dims()[0];self.accumulate(node,channel,adjoint.clone().slice([first..first+rows]));first+=rows;}
                    },
                    Op::Document(parent)=> {
                        let parent=*parent;let root=self.prepared.root.without_autodiff();
                        let gradient=root.slot_values(LogValue::from_tensor(adjoint)).value()
                            .mask_fill(root.call.missing.clone().expand(self.value(parent).dims()),f32::NEG_INFINITY);
                        self.accumulate(parent,channel,gradient);
                    },
                    Op::Cavity(parent,owners)=> {
                        let (parent,owners)=(*parent,owners.clone());let root=self.prepared.root.without_autodiff();
                        let [rows,branches,_]=adjoint.dims();let (batch,queries,_)=root.shape();
                        let gradient=cavity_reverse(adjoint.reshape([rows,branches]),owners,root.slot_document.clone(),batch*root.documents)
                            .reshape([batch*queries,branches,1])
                            .mask_fill(root.call.missing.clone().reshape([batch*queries,1,1]).expand([batch*queries,branches,1]),f32::NEG_INFINITY);
                        self.accumulate(parent,channel,gradient);
                    },
                    Op::Step(parent,emission,groups)=> {
                        let (parent,emission,groups)=(*parent,emission.clone(),Arc::clone(groups));
                        let (input,counts)=reverse(self.value(parent),emission,&groups,self.transition.clone(),self.normalizer.clone(),output,adjoint);
                        self.target_transition(channel,counts);self.accumulate(parent,channel,input);
                    },
                    Op::Initial(parent,owners)=> {
                        let (parent,owners)=(*parent,owners.clone());let states=self.prepared.root.shape().2;
                        let rho=self.prepared.tensor_event_bank().rho.clone().inner().select(0,owners);
                        let visits=Self::posterior(rho.clone()+self.value(parent),output,adjoint);
                        let denominator=logsum(visits.clone(),2)+rho.value();
                        let reduce=|x|logsum(logsum(x,0),1).reshape([states]);
                        self.target_initial(channel,reduce(visits.clone()),reduce(denominator));
                        self.accumulate(parent,channel,logsum(visits,1));
                    },
                }
            }
    }
    fn finish(mut self)->LogCircuitFlows {
        for index in (0..self.entries.len()).rev() {self.reverse_entry(index);}
        self.result
    }
    fn chain(&mut self,emissions:&[LogValue<3>;5],owners:&Tensor<1,Int>)->Node {
        let [rows,width,_]=emissions[0].dims();let mut node=self.zero(rows,width);
        let groups=self.owner_groups(owners);
        for field in (1..5).rev() {node=self.step(node,emissions[field].clone(),Arc::clone(&groups));}
        self.add(node,emissions[0].clone())
    }
    fn supplied(&mut self,starts:&[LogValue<3>;2],ends:&[LogValue<3>;2],weights:&[Tensor<2>;2],owners:&Tensor<1,Int>)->Node {
        let rows=owners.dims()[0];let states=self.prepared.root.shape().2;let mut block=self.zero(rows,1);
        let groups=self.owner_groups(owners);
        for role in (0..2).rev() {
            if role==0 {let zero=LogValue::from_tensor(Tensor::zeros([rows,1,states],&self.transition.device()));block=self.step(block,zero,Arc::clone(&groups));}
            let width=starts[role].dims()[1];
            if width==0 {block=self.constant(LogValue::from_tensor(Tensor::full([rows,1,states],f32::NEG_INFINITY,&self.transition.device())));continue;}
            block=self.expand(block,[rows,width,states]);
            block=self.step(block,ends[role].clone(),Arc::clone(&groups));
            block=self.add(block,starts[role].clone()+weights[role].clone().reshape([rows,width,1]));
            block=self.reduce(block,1);
        }
        let zero=LogValue::from_tensor(Tensor::zeros([rows,1,states],&self.transition.device()));
        self.step(block,zero,groups)
    }
    fn conditioning_message(&mut self)->Node {
        if let Some((empty,positive))=self.branch_messages() {return self.union(empty,positive);}
        let prepared=self.prepared;let (batch,queries,states)=prepared.root.shape();let rows=batch*queries;
        let owners=Tensor::<1,Int>::arange(0..rows as i64,&self.transition.device());
        let local=prepared.local.emissions.each_ref().map(|value|value.clone().inner().reshape([rows,1,states]));
        self.chain(&local,&owners)
    }
    /// Per-owner EMPTY and positive branch chains with evidence, `None` without a branch split.
    fn branch_messages(&mut self)->Option<(Node,Node)> {
        let prepared=self.prepared;let (batch,queries,states)=prepared.root.shape();let rows=batch*queries;
        let owners=Tensor::<1,Int>::arange(0..rows as i64,&self.transition.device());
        let flatten=|value:LogValue<3>|value.inner().reshape([rows,1,states]);
        let branch=prepared.spans.as_ref().map(|spans|&spans.relation).or(prepared.relation.as_ref())?;
        let local=prepared.local.emissions.each_ref().map(|value|flatten(value.clone()));
        let mut empty=prepared.empty.emissions.each_ref().map(|value|flatten(value.clone()));
        empty[0]=flatten(branch[0].clone());let empty=self.chain(&empty,&owners);
        let positive=if let Some(spans)=&prepared.spans {
            let starts=spans.start.each_ref().map(|value|value.clone().inner());let ends=spans.end.each_ref().map(|value|value.clone().inner());
            let weights=spans.weights.each_ref().map(|value|value.clone().inner());
            let node=self.supplied(&starts,&ends,&weights,&owners);self.add(node,flatten(branch[1].clone()))
        }else {let mut local=local;local[0]=flatten(branch[1].clone());self.chain(&local,&owners)};
        Some((empty,positive))
    }
    fn event_alternatives(&mut self,gold:&JointGoldEvents,log_factors:&Tensor<1>)->Node {
        let prepared=self.prepared;let call=&prepared.root.call;let (batch,queries,states)=call.shape();let rows=batch*queries;
        let event=call.prepare_events(gold,&prepared.local.evidence);let bank=prepared.tensor_event_bank();
        let branch=prepared.spans.as_ref().map(|spans|&spans.relation).or(prepared.relation.as_ref());
        let nr=prepared.root.no_relation.or_else(||prepared.root.supplied.as_ref().map(|supplied|supplied.no_relation));
        let mut pieces=Vec::new();let count=gold.host_query.len();
        for first in (0..count).step_by(2048) {
            let last=(first+2048).min(count);let n=last-first;let owners=gold.query.clone().inner().slice([first..last]);
            let select=|value:LogValue<3>|value.inner().reshape([rows,states]).select(0,owners.clone()).reshape([n,1,states]);
            let emission=|field:usize| {
                let unused=event.fields[field].unknown.clone().inner().slice([first..last]).bool_or(event.invalid.clone().inner().slice([first..last]));
                let values=event.fields[field].value.clone().inner().slice([first..last]).mask_fill(unused,-1);
                let selected=bank.leaves[field].point(owners.clone(),values,bank.known.clone().inner(),bank.values.clone().inner(),field,queries).inner();
                selected.mask_where(event.fields[field].unknown.clone().inner().slice([first..last]).reshape([n,1,1]).expand([n,1,states]),select(prepared.local.emissions[field].clone()))
            };
            let relation=emission(0);
            let positive=if let Some(spans)=&bank.spans {
                let starts=std::array::from_fn(|role| {
                    let width=spans[role].start.dims()[1];let field=1+role*2;
                    let incompatible=event.fields[field].unknown.clone().inner().slice([first..last]).bool_not()
                        .bool_and(spans[role].tokens.clone().inner().select(0,owners.clone()).slice([0..n,0..width,0..1]).reshape([n,width])
                            .not_equal(event.fields[field].value.clone().inner().slice([first..last])));
                    spans[role].start.clone().inner().select(0,owners.clone()).mask_fill(incompatible.unsqueeze_dim::<3>(2).expand([n,width,states]),f32::NEG_INFINITY)
                });
                let ends=std::array::from_fn(|role| {
                    let width=spans[role].end.dims()[1];let field=2+role*2;
                    let incompatible=event.fields[field].unknown.clone().inner().slice([first..last]).bool_not()
                        .bool_and(spans[role].tokens.clone().inner().select(0,owners.clone()).slice([0..n,0..width,1..2]).reshape([n,width])
                            .not_equal(event.fields[field].value.clone().inner().slice([first..last])));
                    spans[role].end.clone().inner().select(0,owners.clone()).mask_fill(incompatible.unsqueeze_dim::<3>(2).expand([n,width,states]),f32::NEG_INFINITY)
                });
                let weights=std::array::from_fn(|role|spans[role].factors.clone().inner().select(0,owners.clone()));
                self.supplied(&starts,&ends,&weights,&owners)
            }else {
                let groups=self.owner_groups(&owners);
                let mut node=self.zero(n,1);for field in (1..5).rev() {node=self.step(node,emission(field),Arc::clone(&groups));}node
            };
            let message=if let Some(branch)=branch {
                let known=event.fields[0].unknown.clone().inner().slice([first..last]).bool_not().reshape([n,1,1]).expand([n,1,states]);
                let is_empty=event.fields[0].value.clone().inner().slice([first..last]).equal_elem(nr.unwrap() as i64).reshape([n,1,1]).expand([n,1,states]);
                let active=(1..5).map(|field|event.fields[field].unknown.clone().inner().slice([first..last]))
                    .reduce(|a,b|a.bool_and(b)).unwrap().bool_not().reshape([n,1,1]).expand([n,1,states]);
                let positive_relation=select(branch[1].clone()).mask_where(known.clone(),relation.clone()).mask_fill(known.clone().bool_and(is_empty.clone()),f32::NEG_INFINITY);
                let positive=self.add(positive,positive_relation);
                let mut empty=prepared.empty.emissions.each_ref().map(|value|select(value.clone()));
                empty[0]=select(branch[0].clone()).mask_where(known.clone(),relation)
                    .mask_fill(known.bool_and(is_empty.bool_not()).bool_or(active),f32::NEG_INFINITY);
                let empty=self.chain(&empty,&owners);self.union(empty,positive)
            }else {self.add(positive,relation)};
            let constant=LogValue::from_tensor(log_factors.clone().inner().slice([first..last]).reshape([n,1,1])
                .expand([n,1,states]).mask_fill(event.invalid.clone().inner().slice([first..last]).reshape([n,1,1]).expand([n,1,states]),f32::NEG_INFINITY));
            pieces.push(self.add(message,constant));
        }
        self.cat(pieces)
    }
    fn event_messages(&mut self,gold:&JointGoldEvents,log_factors:&Tensor<1>)->Node {
        let alternatives=self.event_alternatives(gold,log_factors);
        self.alias_union(alternatives,gold)
    }
    fn root_partition(&mut self,slots:Node)->Node {
        let (batch,queries,_)=self.prepared.root.shape();let branches=self.prepared.root.root_states();
        let slots=self.reshape(slots,[batch,queries,branches]);let documents=self.document(slots);
        let scores=self.add(documents,self.prepared.root_prior.clone().inner());self.reduce(scores,2)
    }
}
