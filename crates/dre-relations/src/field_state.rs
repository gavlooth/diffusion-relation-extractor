//! Centered Gaussian annotation state on canonical source-boundary supports.
use std::{collections::BTreeMap, sync::Arc};
use burn::prelude::*;
use burn::tensor::{IndexingUpdateOp, activation::log_softmax};
use crate::diffusion_process::{Schedule, STEPS, schedule};
use crate::joint_circuit::RelationDomains;
use crate::plan::{Slot, SlotPlan, SlotTensors, boolean, float, int};
use crate::pointer::{PointerEndpoint, SourcePointerContext, position_features};

#[derive(Debug, Clone)]
pub struct FieldAssignment { pub relation: usize, pub endpoints: [PointerEndpoint; 4] }
#[derive(Debug, Clone)]
pub struct FieldConstraint { pub values: FieldAssignment, pub known: [bool; 5] }

#[derive(Debug, Clone)]
struct DocumentReference {
    boundaries: Vec<usize>,
    pairs: Vec<PointerEndpoint>,
    aliases: Vec<Vec<PointerEndpoint>>,
    lookup: BTreeMap<PointerEndpoint, usize>,
    owners: Tensor<1, Int>,
    canonical: Tensor<1, Int>,
    tokens: Tensor<1, Int>,
    bytes: Tensor<1, Int>,
    weights: Tensor<2>,
}
/// Supports and reverse aliases are immutable and shared across trajectory states.
/// Endpoints are sorted unique raw boundaries, positive NONE, then inactive.
#[derive(Debug, Clone)]
pub struct FieldReference {
    documents: Arc<Vec<DocumentReference>>,
    owner_documents: Arc<Vec<usize>>,
    owners: Arc<Vec<Option<Slot>>>,
    positions: Tensor<3>,
    graph_offsets: Tensor<1, Int>,
    graph_edges: Tensor<1, Int>,
    /// Transpose of `graph_*`: the queries that read each key.
    graph_reverse_offsets: Tensor<1, Int>,
    graph_reverse_edges: Tensor<1, Int>,
    inactive_indices: Tensor<3, Int>,
    legal: Tensor<3, Bool>,
    counts: Tensor<3>,
    batch: usize,
    queries: usize,
    width: usize,
    classes: usize,
    maximum: usize,
    /// H049 phase-2 calls: slots that carry a state. `None`: every real slot does.
    materialised: Option<Arc<Vec<bool>>>,
}
impl FieldReference {
    /// Keep the symmetric, nonempty document-local source graph unchanged.
    pub fn new(plan: &SlotPlan, context: &SourcePointerContext) -> Result<Self, String> {
        let batch=plan.batch(); let queries=plan.slots_per_row();
        let width=context.none+1; let classes=context.byte_classes; let device=context.values.device();
        let host_phase=dre_core::profile::phase("field_reference.host",||device.clone());
        let mut documents=Vec::new(); let mut rows=Vec::with_capacity(batch);
        for row in 0..batch {
            let mut row_documents=Vec::new();
            for document in 0..plan.documents_in_row(row) {
                row_documents.push(documents.len());
                let mut boundary_aliases=BTreeMap::<usize,Vec<PointerEndpoint>>::new();
                let (first,last)=plan.document_range(row,document);
                for token in first..=last {
                    let metadata=context.token_offsets[row][token].as_ref().ok_or("missing legal source token")?;
                    for &byte_offset in &metadata.valid_offsets {
                        if byte_offset>=classes { return Err("legal byte offset exceeds pointer classes".into()); }
                        boundary_aliases.entry(metadata.start+byte_offset).or_default().push(PointerEndpoint {token,byte_offset});
                    }
                }
                let boundaries=boundary_aliases.keys().copied().collect::<Vec<_>>();
                let mut aliases=boundary_aliases.into_values().collect::<Vec<_>>();
                for addresses in &mut aliases { addresses.sort_unstable(); addresses.dedup(); }
                aliases.push(vec![PointerEndpoint { token:context.none, byte_offset:0 }]);
                aliases.push(Vec::new());
                let mut pairs=Vec::new(); let mut lookup=BTreeMap::new();
                let mut canonical=Vec::new(); let mut tokens=Vec::new(); let mut bytes=Vec::new(); let mut weights=Vec::new();
                for (index,addresses) in aliases.iter().enumerate() {
                    for &pair in addresses {
                        pairs.push(pair); lookup.insert(pair,index);
                        canonical.push(index as i32); tokens.push(pair.token as i32); bytes.push(pair.byte_offset as i32);
                        weights.push(1.0/addresses.len() as f32);
                    }
                }
                pairs.sort_unstable();
                let count=canonical.len();
                let owner_indices=plan.rows()[row].iter().enumerate().filter_map(|(query,slot)|
                    (slot.document==document).then_some((row*queries+query) as i32)).collect::<Vec<_>>();
                let owner_count=owner_indices.len();
                documents.push(DocumentReference { boundaries,pairs,aliases,lookup,
                    owners:int(owner_indices,[owner_count],&device), canonical:int(canonical,[count],&device),
                    tokens:int(tokens,[count],&device), bytes:int(bytes,[count],&device),
                    weights:float(weights,[1,count],&device) });
            }
            rows.push(row_documents);
        }
        if documents.is_empty() { return Err("field state requires a source document".into()); }
        let owners=(0..batch).flat_map(|row|(0..queries).map(move |query|plan.slot(row,query).copied())).collect::<Vec<_>>();
        let owner_documents=owners.iter().map(|slot|slot.map_or(0,|slot|rows[slot.row][slot.document])).collect::<Vec<_>>();
        let maximum=documents.iter().map(|d|d.aliases.len()).max().unwrap();
        let mut legal=vec![false;batch*queries*maximum]; let mut counts=vec![1.0;batch*queries];
        for owner in 0..batch*queries {
            let count=documents[owner_documents[owner]].aliases.len();
            if owners[owner].is_some() { legal[owner*maximum..owner*maximum+count].fill(true); counts[owner]=count as f32; }
            else { legal[owner*maximum+count-1]=true; }
        }
        // SlotPlan ranges enumerate every real logical record once, even after a permutation.
        let query_ranges=(0..batch).map(|row| {
            let mut ranges=vec![Vec::<std::ops::Range<usize>>::new();plan.documents_in_row(row)];
            for (query,slot) in plan.rows()[row].iter().enumerate() {
                let ranges=&mut ranges[slot.document];
                if let Some(last)=ranges.last_mut().filter(|last|last.end==query) { last.end=query+1; }
                else { ranges.push(query..query+1); }
            }
            ranges
        }).collect::<Vec<_>>();
        let document_edges=query_ranges.iter().flatten().map(|ranges| {
            let count=ranges.iter().map(|range|range.len()).sum::<usize>(); count*count
        }).sum::<usize>();
        let padding_edges=batch*queries-plan.slot_count(); let edge_count=document_edges+padding_edges;
        let mut offsets=Vec::with_capacity(batch*queries+1); let mut edges=Vec::with_capacity(edge_count); offsets.push(0);
        let hidden=context.values.dims()[2]; let mut positions=vec![0.0;batch*queries*hidden];
        for row in 0..batch { for query in 0..queries {
            if let Some(slot)=plan.slot(row,query) {
                for (channel,value) in position_features(slot.logical_id,hidden).enumerate() { positions[(row*queries+query)*hidden+channel]=value; }
                edges.extend(query_ranges[row][slot.document].iter().flat_map(|range|range.clone()).map(|other|(row*queries+other) as i32));
            } else { edges.push((row*queries+query) as i32); }
            offsets.push(edges.len() as i32);
        }}
        let inactive_indices=owner_documents.iter().map(|&document|(documents[document].aliases.len()-1) as i32).collect();
        drop(host_phase);
        dre_core::profile::phase_values("field_reference_shape",&[batch as f32,queries as f32,document_edges as f32,padding_edges as f32]);
        // Complete-document rows and private self edges: the graph is its own transpose.
        let (graph_offsets,graph_edges)=(int(offsets,[batch*queries+1],&device),int(edges,[edge_count],&device));
        Ok(Self { documents:Arc::new(documents),owner_documents:Arc::new(owner_documents),owners:Arc::new(owners),
            positions:float(positions,[batch,queries,hidden],&device),graph_reverse_offsets:graph_offsets.clone(),
            graph_reverse_edges:graph_edges.clone(),graph_offsets,graph_edges,inactive_indices:int(inactive_indices,[batch,queries,1],&device),
            legal:boolean(legal,[batch,queries,maximum],&device),counts:float(counts,[batch,queries,1],&device),
            batch,queries,width,classes,maximum,materialised:None })
    }
    /// H049 (design §23): unmaterialised slots read the materialised slots of their document
    /// and themselves; materialised slots read materialised slots only, so their outputs equal
    /// a call without the unmaterialised rows. Unmaterialised rows must hold the hidden state.
    /// The graph is not symmetric, so its transpose is built for the key/value backward.
    pub fn with_materialised(&self,materialised:Vec<bool>)->Result<Self,String> {
        let owners=self.batch*self.queries;
        if materialised.len()!=owners {return Err("materialised flags need one entry per owner".into());}
        let device=self.graph_offsets.device();
        let mut offsets=Vec::with_capacity(owners+1);let mut edges=Vec::new();offsets.push(0);
        for owner in 0..owners {
            match self.owners[owner] {
                Some(slot)=>{
                    let row=owner/self.queries;
                    edges.extend((row*self.queries..(row+1)*self.queries).filter(|&other|materialised[other]
                        &&self.owners[other].is_some_and(|peer|peer.document==slot.document)).map(|other|other as i32));
                    if !materialised[owner] {edges.push(owner as i32);}
                }
                None=>edges.push(owner as i32),
            }
            offsets.push(edges.len() as i32);
        }
        let count=edges.len();
        let mut reverse_offsets=vec![0i32;owners+1];
        for &key in &edges {reverse_offsets[key as usize+1]+=1;}
        for owner in 0..owners {reverse_offsets[owner+1]+=reverse_offsets[owner];}
        let mut next=reverse_offsets[..owners].to_vec();let mut reverse_edges=vec![0i32;count];
        for query in 0..owners {
            for &key in &edges[offsets[query] as usize..offsets[query+1] as usize] {
                reverse_edges[next[key as usize] as usize]=query as i32;next[key as usize]+=1;
            }
        }
        Ok(Self {graph_offsets:int(offsets,[owners+1],&device),graph_edges:int(edges,[count],&device),
            graph_reverse_offsets:int(reverse_offsets,[owners+1],&device),graph_reverse_edges:int(reverse_edges,[count],&device),
            materialised:Some(Arc::new(materialised)),..self.clone()})
    }
    pub fn materialised(&self)->Option<&[bool]> { self.materialised.as_deref().map(Vec::as_slice) }
    pub fn positions(&self)->Tensor<3> { self.positions.clone() }
    pub fn detached_for(&self,autodiff:bool)->Self {
        let mut result=self.clone();
        result.positions=convert3(self.positions.clone(),autodiff);
        result.counts=convert3(self.counts.clone(),autodiff);
        result
    }
    pub fn slots(&self,slots:&SlotTensors)->SlotTensors {
        SlotTensors { graph_offsets:self.graph_offsets.clone(),graph_edges:self.graph_edges.clone(),
            graph_reverse_offsets:self.graph_reverse_offsets.clone(),graph_reverse_edges:self.graph_reverse_edges.clone(),..slots.clone() }
    }
    pub fn legal_pairs(&self,owner:usize)->&[PointerEndpoint] { &self.document(owner).pairs }
    pub fn boundaries(&self,owner:usize)->&[usize] { &self.document(owner).boundaries }
    pub fn aliases(&self,owner:usize,canonical:usize)->&[PointerEndpoint] {
        self.document(owner).aliases.get(canonical).map_or(&[],Vec::as_slice)
    }
    pub fn canonical_index(&self,owner:usize,endpoint:PointerEndpoint)->Option<usize> {
        self.owners.get(owner)?.as_ref()?;
        self.document(owner).lookup.get(&endpoint).copied()
    }
    pub fn boundary_index(&self,owner:usize,raw_boundary:usize)->Option<usize> {
        self.boundaries(owner).binary_search(&raw_boundary).ok()
    }
    pub fn none_index(&self,owner:usize)->usize { self.document(owner).boundaries.len() }
    pub fn inactive_index(&self,owner:usize)->usize { self.none_index(owner)+1 }
    pub fn endpoint_support_size(&self,owner:usize)->usize {
        if self.owners[owner].is_some() { self.document(owner).aliases.len() } else { 1 }
    }
    pub fn maximum_support(&self)->usize { self.maximum }
    pub fn owner_document(&self,owner:usize)->Option<(usize,usize)> { self.owners.get(owner)?.map(|slot|(slot.row,slot.document)) }
    pub fn logical_slot(&self,owner:usize)->Option<usize> { self.owners.get(owner)?.map(|slot|slot.logical_id) }
    pub fn endpoint_legal_mask(&self)->Tensor<3,Bool> { self.legal.clone() }
    fn document(&self,owner:usize)->&DocumentReference { &self.documents[self.owner_documents[owner]] }
    fn project(&self,probabilities:Tensor<3>)->(Tensor<3>,Tensor<3>) {
        let device=probabilities.device(); let owners=self.batch*self.queries;
        let probabilities=probabilities.reshape([owners,self.maximum]);
        let mut token=Tensor::<2>::zeros([owners,self.width],&device);
        let mut byte=Tensor::<2>::zeros([owners,self.classes],&device);
        for document in self.documents.iter() {
            let count=document.owners.dims()[0]; if count==0 { continue; }
            let weights=if device.is_autodiff() { document.weights.clone().inner().autodiff().detach() } else { document.weights.clone().inner() };
            let mass=probabilities.clone().select(0,document.owners.clone()).select(1,document.canonical.clone())*weights;
            let tokens=Tensor::<2>::zeros([count,self.width],&device).select_assign(1,document.tokens.clone(),mass.clone(),IndexingUpdateOp::Add);
            let bytes=Tensor::<2>::zeros([count,self.classes],&device).select_assign(1,document.bytes.clone(),mass,IndexingUpdateOp::Add);
            token=token.select_assign(0,document.owners.clone(),tokens,IndexingUpdateOp::Assign);
            byte=byte.select_assign(0,document.owners.clone(),bytes,IndexingUpdateOp::Assign);
        }
        (token.reshape([self.batch,self.queries,self.width]),byte.reshape([self.batch,self.queries,self.classes]))
    }
}

#[derive(Debug,Clone)]
struct ExactFields {
    values:Tensor<3,Int>,
    canonical:Tensor<3,Int>,
    mask:Tensor<3,Bool>,
    host:Vec<[Option<usize>;5]>,
}
#[derive(Debug,Clone)]
pub struct FieldState {
    /// Derived reductions for existing additive embeddings and modal diagnostics.
    pub relation:Tensor<3>,
    pub token:[Tensor<3>;4],
    pub byte:Tensor<4>,
    pub time_features:Tensor<3>,
    pub no_relation:usize,
    relation_y:Tensor<3>,
    endpoint_y:Tensor<4>,
    relation_log:Tensor<3>,
    endpoint_log:Tensor<4>,
    relation_legal:Tensor<3,Bool>,
    relation_counts:Tensor<3>,
    relation_supports:Arc<Vec<Arc<Vec<usize>>>>,
    grids:Arc<BTreeMap<usize,Arc<Schedule>>>,
    reference:FieldReference,
    times:Vec<usize>,
    progress:Tensor<3>,
    clean:Tensor<3,Int>,
    exact:Option<ExactFields>,
}
fn convert3(value:Tensor<3>,autodiff:bool)->Tensor<3> {
    if autodiff { value.inner().autodiff().detach() } else { value.inner().detach() }
}
fn convert4(value:Tensor<4>,autodiff:bool)->Tensor<4> {
    if autodiff { value.inner().autodiff().detach() } else { value.inner().detach() }
}
fn gaussian_affine<const D:usize>(previous:Tensor<D>,mean:Tensor<D>,noise:Tensor<D>,
    a:Tensor<D>,b:Tensor<D>,sigma:Tensor<D>,legal:Tensor<D,Bool>)->Tensor<D> {
    (previous*a+mean*b+noise*sigma).mask_fill(legal.bool_not(),0.0)
}
impl FieldState {
    /// Immutable semantic identities; absent exact conditioning allocates nothing.
    pub fn canonical_conditioning(&self)->Option<&[[Option<usize>;5]]> {
        self.exact.as_ref().map(|exact|exact.host.as_slice())
    }
    pub(crate) fn canonical_relation_supports(&self)->&Arc<Vec<Arc<Vec<usize>>>> {
        &self.relation_supports
    }
    pub fn hidden(plan:&SlotPlan,domains:&RelationDomains,reference:&FieldReference,labels:usize,no_relation:usize)->Result<Self,String> {
        let batch=plan.batch();let queries=plan.slots_per_row();let owners=batch*queries;let device=reference.positions.device();
        if labels==0||no_relation>=labels||[batch,queries]!=[reference.batch,reference.queries] { return Err("hidden field support shape mismatch".into()); }
        let mut supports=Vec::with_capacity(owners); let mut legal=vec![false;owners*labels]; let mut counts=Vec::with_capacity(owners);
        let mut grids=BTreeMap::new();
        let mut domain_supports=Vec::<Arc<Vec<usize>>>::new();
        for owner in 0..owners {
            let allowed=domains.labels(owner/queries,owner%queries);
            if allowed.is_empty()||!allowed.contains(&no_relation)||allowed.iter().any(|&label|label>=labels) { return Err("field state has no legal EMPTY relation".into()); }
            for &label in allowed { legal[owner*labels+label]=true; }
            counts.push(allowed.len() as f32);
            for n in [allowed.len(),reference.endpoint_support_size(owner)] {
                if !grids.contains_key(&n) { grids.insert(n,schedule(n)?); }
            }
            let support=if let Some(support)=domain_supports.iter().find(|support|support.as_slice()==allowed) { support.clone() }
                else { let support=Arc::new(allowed.to_vec());domain_supports.push(support.clone());support };
            supports.push(support);
        }
        let maximum=reference.maximum;
        let mut result=Self { relation:Tensor::zeros([batch,queries,labels],&device),
            token:std::array::from_fn(|_|Tensor::zeros([batch,queries,reference.width],&device)),
            byte:Tensor::zeros([batch,queries,4,reference.classes],&device),
            time_features:Tensor::zeros([batch,queries,15],&device),no_relation,
            relation_y:Tensor::zeros([batch,queries,labels],&device),endpoint_y:Tensor::zeros([batch,queries,4,maximum],&device),
            relation_log:Tensor::zeros([batch,queries,labels],&device),endpoint_log:Tensor::zeros([batch,queries,4,maximum],&device),
            relation_legal:boolean(legal,[batch,queries,labels],&device),relation_counts:float(counts,[batch,queries,1],&device),
            relation_supports:Arc::new(supports),grids:Arc::new(grids),reference:reference.clone(),
            times:vec![STEPS;owners],progress:Tensor::zeros([batch,queries,5],&device),
            clean:int(vec![0;owners*5],[batch,queries,5],&device),exact:None };
        result.refresh()?; Ok(result)
    }
    pub fn corrupt(plan:&SlotPlan,domains:&RelationDomains,reference:&FieldReference,labels:usize,no_relation:usize,
        assignments:&[Option<FieldAssignment>],times:&[usize],keys:&[Vec<u64>],seed:u64,purpose:usize)->Result<Self,String> {
        let mut state=Self::hidden(plan,domains,reference,labels,no_relation)?;
        if times.len()!=state.times.len()||times.iter().enumerate().any(|(owner,&time)|
            reference.owner_document(owner).is_some()&&(time==0||time>STEPS)) {
            return Err("direct corruption needs one time in 1..=K per real owner".into());
        }
        state.transition(assignments,reference,times,keys,seed,purpose,true)?; Ok(state)
    }
    /// Equal destinations freeze every tensor entry of the owner's master state.
    /// A sampled EMPTY ignores arbitrary endpoint aliases and maps to four inactive values.
    pub fn bridge(&mut self,assignments:&[Option<FieldAssignment>],reference:&FieldReference,destinations:&[usize],
        keys:&[Vec<u64>],seed:u64,purpose:usize)->Result<(),String> {
        self.transition(assignments,reference,destinations,keys,seed,purpose,false)
    }
    fn transition(&mut self,assignments:&[Option<FieldAssignment>],reference:&FieldReference,destinations:&[usize],
        keys:&[Vec<u64>],seed:u64,purpose:usize,direct:bool)->Result<(),String> {
        let [batch,queries,labels]=self.relation.dims();let owners=batch*queries;let maximum=reference.maximum;
        if assignments.len()!=owners||destinations.len()!=owners||[batch,queries,maximum]!=[reference.batch,reference.queries,self.reference.maximum] {
            return Err("Gaussian state transition shape mismatch".into());
        }
        let mut clean=vec![0i32;owners*5];let mut changed=vec![false;owners];
        let mut parameters=vec![0.0f32;owners*5*3];
        let mut streams=vec![[0u32;2];owners*5];
        let mut enabled=vec![false;owners*5];
        for owner in 0..owners {
            let destination=destinations[owner];let source=self.times[owner];
            let Some((row,document))=reference.owner_document(owner) else { continue; };
            if destination>STEPS||(!direct&&destination>source) { return Err("reverse destination exceeds current time".into()); }
            if !direct&&destination==source { continue; }
            let occurrence=*keys.get(row).and_then(|row|row.get(document)).ok_or("missing diffusion document-occurrence key")?;
            let assignment=assignments[owner].as_ref();
            if destination<STEPS&&assignment.is_none() { return Err("finite Gaussian corruption requires a whole-document clean sample".into()); }
            let selected=if let Some(assignment)=assignment { self.canonical_assignment(owner,assignment)? }
                else { [self.no_relation,reference.inactive_index(owner),reference.inactive_index(owner),reference.inactive_index(owner),reference.inactive_index(owner)] };
            if let Some(exact)=&self.exact {
                for (field,value) in selected.iter().enumerate() {
                    if exact.host[owner][field].is_some_and(|known|known!=*value) { return Err("clean draw violates a supplied field".into()); }
                }
            }
            changed[owner]=true;
            for field in 0..5 {
                clean[owner*5+field]=selected[field] as i32;
                let n=if field==0 { self.relation_supports[owner].len() } else { reference.endpoint_support_size(owner) };
                let grid=&self.grids[&n];
                let (a,b,variance)=if n==1 { (0.0,0.0,0.0) }
                    else if direct { if destination==STEPS {(0.0,0.0,0.0)}else{let row=grid.rows[destination];(0.0,row.a,row.variance)} }
                    else { let bridge=grid.bridge(source,destination)?;(bridge.a,bridge.b,bridge.variance) };
                let offset=(owner*5+field)*3; parameters[offset]=a as f32;parameters[offset+1]=b as f32;parameters[offset+2]=variance.sqrt() as f32;
                enabled[owner*5+field]=variance>0.0&&!self.exact.as_ref().is_some_and(|exact|exact.host[owner][field].is_some());
                streams[owner*5+field]=crate::gpu_diffusion_noise::stream(seed,occurrence,reference.logical_slot(owner).unwrap(),field,
                    if direct {STEPS+1}else{source},destination,purpose);
            }
        }
        if !changed.iter().any(|&changed|changed) { return Ok(()); }
        let device=self.relation_y.device();let selected=int(clean,[batch,queries,5],&device);
        let changed_mask=boolean(changed.clone(),[batch,queries,1],&device);
        let parameters=float(parameters,[owners,5,3],&device);
        let relation_streams=(0..owners).map(|owner|streams[owner*5]).collect::<Vec<_>>();
        let relation_enabled=(0..owners).map(|owner|enabled[owner*5]).collect::<Vec<_>>();
        let endpoint_streams=(0..owners).flat_map(|owner|(1..5).map({let streams=&streams;move |field|streams[owner*5+field]})).collect::<Vec<_>>();
        let endpoint_enabled=(0..owners).flat_map(|owner|(1..5).map({let enabled=&enabled;move |field|enabled[owner*5+field]})).collect::<Vec<_>>();
        let relation_noise=crate::gpu_diffusion_noise::normal(self.relation_y.clone().inner().reshape([owners,labels]),
            &relation_streams,&relation_enabled,self.relation_legal.clone().reshape([owners,labels])).reshape([batch,queries,labels]);
        let relation_noise=convert3(relation_noise,device.is_autodiff());
        let endpoint_legal=self.endpoint_legal_mask();
        let endpoint_noise=crate::gpu_diffusion_noise::normal(self.endpoint_y.clone().inner().reshape([owners*4,maximum]),
            &endpoint_streams,&endpoint_enabled,endpoint_legal.clone().reshape([owners*4,maximum])).reshape([batch,queries,4,maximum]);
        let endpoint_noise=convert4(endpoint_noise,device.is_autodiff());
        let rv=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels]);
        let ev=Tensor::<1,Int>::arange(0..maximum as i64,&device).reshape([1,1,1,maximum]);
        let relation_mean=(rv.equal(selected.clone().slice([0..batch,0..queries,0..1])).float()-self.relation_counts.clone().recip())
            .mask_fill(self.relation_legal.clone().bool_not(),0.0);
        let endpoint_mean=(ev.equal(selected.clone().slice([0..batch,0..queries,1..5]).unsqueeze_dim::<4>(3)).float()
            -self.reference.counts.clone().recip().unsqueeze_dim::<4>(2)).mask_fill(endpoint_legal.clone().bool_not(),0.0);
        let r=parameters.clone().slice([0..owners,0..1,0..3]).reshape([batch,queries,3]);
        let e=parameters.slice([0..owners,1..5,0..3]).reshape([batch,queries,4,3]);
        let rp=|coordinate|r.clone().slice([0..batch,0..queries,coordinate..coordinate+1]);
        let ep=|coordinate|e.clone().slice([0..batch,0..queries,0..4,coordinate..coordinate+1]);
        let relation=gaussian_affine(self.relation_y.clone(),relation_mean,relation_noise,
            rp(0),rp(1),rp(2),self.relation_legal.clone());
        let endpoint=gaussian_affine(self.endpoint_y.clone(),endpoint_mean,endpoint_noise,
            ep(0),ep(1),ep(2),endpoint_legal);
        self.relation_y=self.relation_y.clone().mask_where(changed_mask.clone().expand([batch,queries,labels]),relation);
        self.endpoint_y=self.endpoint_y.clone().mask_where(changed_mask.clone().unsqueeze_dim::<4>(2).expand([batch,queries,4,maximum]),endpoint);
        self.clean=self.clean.clone().mask_where(changed_mask.expand([batch,queries,5]),selected);
        for owner in 0..owners { if changed[owner] { self.times[owner]=destinations[owner]; } }
        self.refresh()
    }
    fn canonical_assignment(&self,owner:usize,assignment:&FieldAssignment)->Result<[usize;5],String> {
        if !self.relation_supports[owner].contains(&assignment.relation) { return Err("clean relation outside legal support".into()); }
        let mut values=[self.reference.inactive_index(owner);5];values[0]=assignment.relation;
        if assignment.relation!=self.no_relation {
            for field in 0..4 { values[field+1]=self.reference.canonical_index(owner,assignment.endpoints[field]).ok_or("clean endpoint outside legal source aliases")?; }
        }
        Ok(values)
    }
    fn refresh(&mut self)->Result<(),String> {
        let [batch,queries,labels]=self.relation_y.dims();let owners=batch*queries;let maximum=self.reference.maximum;
        let device=self.relation_y.device();let mut features=Vec::with_capacity(owners*15);let mut progress=Vec::with_capacity(owners*5);
        let mut coefficients=Vec::with_capacity(owners*5);
        for owner in 0..owners { for field in 0..5 {
            let supplied=self.exact.as_ref().is_some_and(|exact|exact.host[owner][field].is_some());
            let time=if supplied {0}else{self.times[owner]};
            let n=if field==0 {self.relation_supports[owner].len()}else{self.reference.endpoint_support_size(owner)};
            let row=self.grids[&n].rows[time];
            features.extend([time as f32/STEPS as f32,row.a as f32,row.sigma() as f32]);
            coefficients.push(if time==0||time==STEPS||n==1 {0.0}else{(row.a/row.variance) as f32});
            progress.push(if self.reference.owners[owner].is_some() {1.0-time as f32/STEPS as f32}else{0.0});
        }}
        self.time_features=float(features,[batch,queries,15],&device);
        self.progress=float(progress,[batch,queries,5],&device);
        let coefficients=float(coefficients,[batch,queries,5],&device);
        self.relation_log=log_softmax((self.relation_y.clone()*coefficients.clone().slice([0..batch,0..queries,0..1]))
            .mask_fill(self.relation_legal.clone().bool_not(),f32::NEG_INFINITY),2);
        self.endpoint_log=log_softmax((self.endpoint_y.clone()*coefficients.slice([0..batch,0..queries,1..5]).unsqueeze_dim::<4>(3))
            .mask_fill(self.endpoint_legal_mask().bool_not(),f32::NEG_INFINITY),3);
        if self.times.contains(&0) {
            let at_clean=boolean(self.times.iter().map(|&time|time==0).collect(),[batch,queries,1],&device);
            self.apply_points(self.clean.clone(),at_clean.expand([batch,queries,5]));
        }
        if let Some(exact)=&self.exact { self.apply_points(exact.canonical.clone(),exact.mask.clone()); }
        let relation_exempt=self.relation_legal.clone().bool_not().bool_or(
            self.exact_mask().slice([0..batch,0..queries,0..1]).bool_or(boolean(self.times.iter().map(|&time|time==0).collect(),[batch,queries,1],&device)).expand([batch,queries,labels]));
        let endpoint_exempt=self.endpoint_legal_mask().bool_not().bool_or(
            self.exact_mask().slice([0..batch,0..queries,1..5]).unsqueeze_dim::<4>(3)
                .bool_or(boolean(self.times.iter().map(|&time|time==0).collect(),[batch,queries,1,1],&device)).expand([batch,queries,4,maximum]));
        let finite=Tensor::cat(vec![
            self.relation_y.clone().is_finite().all().reshape([1]),
            self.endpoint_y.clone().is_finite().all().reshape([1]),
            self.relation_log.clone().mask_fill(relation_exempt,0.0).is_finite().all().reshape([1]),
            self.endpoint_log.clone().mask_fill(endpoint_exempt,0.0).is_finite().all().reshape([1])],0).all().into_scalar::<bool>();
        if !finite { return Err("nonfinite Gaussian annotation state; no redraw, clamp, or support deletion is permitted".into()); }
        self.relation=self.relation_log.clone().exp();
        let probabilities=self.endpoint_z();let mut tokens=Vec::with_capacity(4);let mut bytes=Vec::with_capacity(4);
        for field in 0..4 {
            let probabilities=probabilities.clone().slice([0..batch,0..queries,field..field+1,0..maximum]).reshape([batch,queries,maximum]);
            let (token,byte)=self.reference.project(probabilities);tokens.push(token);bytes.push(byte.unsqueeze_dim::<4>(2));
        }
        self.token=tokens.try_into().unwrap();self.byte=Tensor::cat(bytes,2);Ok(())
    }
    fn apply_points(&mut self,values:Tensor<3,Int>,mask:Tensor<3,Bool>) {
        let [batch,queries,labels]=self.relation_y.dims();let maximum=self.reference.maximum;let device=self.relation_y.device();
        let relation=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels])
            .equal(values.clone().slice([0..batch,0..queries,0..1]));
        let endpoint=Tensor::<1,Int>::arange(0..maximum as i64,&device).reshape([1,1,1,maximum])
            .equal(values.slice([0..batch,0..queries,1..5]).unsqueeze_dim::<4>(3));
        let rm=mask.clone().slice([0..batch,0..queries,0..1]).expand([batch,queries,labels]);
        let em=mask.slice([0..batch,0..queries,1..5]).unsqueeze_dim::<4>(3).expand([batch,queries,4,maximum]);
        self.relation_log=self.relation_log.clone().mask_where(rm.clone(),Tensor::zeros([batch,queries,labels],&device).mask_fill(relation.clone().bool_not(),f32::NEG_INFINITY));
        self.endpoint_log=self.endpoint_log.clone().mask_where(em.clone(),Tensor::zeros([batch,queries,4,maximum],&device).mask_fill(endpoint.clone().bool_not(),f32::NEG_INFINITY));
        self.relation_y=self.relation_y.clone().mask_where(rm,(relation.float()-self.relation_counts.clone().recip()).mask_fill(self.relation_legal.clone().bool_not(),0.0));
        self.endpoint_y=self.endpoint_y.clone().mask_where(em,(endpoint.float()-self.reference.counts.clone().recip().unsqueeze_dim::<4>(2)).mask_fill(self.endpoint_legal_mask().bool_not(),0.0));
    }
    pub fn with_supplied(mut self,constraints:&[Option<FieldConstraint>],reference:&FieldReference,domains:&RelationDomains)->Result<Self,String> {
        let [batch,queries,labels]=self.relation.dims();let owners=batch*queries;
        if constraints.len()!=owners||[batch,queries]!=[reference.batch,reference.queries] { return Err("supplied field shape mismatch".into()); }
        let mut host=self.exact.as_ref().map_or_else(||vec![[None;5];owners],|exact|exact.host.clone());
        let mut values=vec![-1i32;owners*9];
        // Retain an existing exact payload when adding compatible supplied fields.
        if let Some(exact)=&self.exact {
            for owner in 0..owners { for field in 0..5 { if let Some(value)=exact.host[owner][field] {
                if field==0 { values[owner*9]=value as i32; }
                else { let pair=reference.aliases(owner,value)[0];values[owner*9+field]=pair.token as i32;values[owner*9+field+4]=pair.byte_offset as i32; }
            }}}
        }
        for (owner,constraint) in constraints.iter().enumerate() { if let Some(c)=constraint {
            if reference.owner_document(owner).is_none() { return Err("supplied constraint addresses a padded owner".into()); }
            for field in 0..5 { if c.known[field] {
                let value=if field==0 {
                    if c.values.relation>=labels||!domains.labels(owner/queries,owner%queries).contains(&c.values.relation) { return Err("supplied relation outside legal support".into()); }
                    values[owner*9]=c.values.relation as i32;c.values.relation
                } else {
                    let endpoint=c.values.endpoints[field-1];
                    let value=reference.canonical_index(owner,endpoint).ok_or("supplied endpoint outside legal source aliases")?;
                    values[owner*9+field]=endpoint.token as i32;values[owner*9+field+4]=endpoint.byte_offset as i32;value
                };
                if host[owner][field].is_some_and(|previous|previous!=value) { return Err("contradictory supplied fields".into()); }
                host[owner][field]=Some(value);
            }}
            if host[owner][1..].iter().any(Option::is_some)
                && (host[owner][0]==Some(self.no_relation)||!self.relation_supports[owner].iter().any(|&label|label!=self.no_relation)) {
                return Err("supplied active endpoint is incompatible with the legal EMPTY-only relation condition".into());
            }
        }}
        if host.iter().all(|fields|fields.iter().all(Option::is_none)) { return Ok(self); }
        let canonical=host.iter().flat_map(|fields|fields.iter().map(|value|value.map_or(-1,|value|value as i32))).collect();
        let mask=host.iter().flat_map(|fields|fields.iter().map(Option::is_some)).collect();
        let device=self.relation_y.device();
        self.exact=Some(ExactFields {values:int(values,[batch,queries,9],&device),canonical:int(canonical,[batch,queries,5],&device),
            mask:boolean(mask,[batch,queries,5],&device),host});
        self.refresh()?;Ok(self)
    }
    /// The same documents' master state on another set of their slots. `rows[owner]` names the
    /// owner of `self` whose state (soft values, clean draw and time) continues at `owner` of
    /// `target`; `None` keeps `target`'s own state, normally all-hidden. A carried slot keeps its
    /// logical ID, so its noise streams and position features do not change with the set.
    pub fn carried(&self,mut target:Self,rows:&[Option<usize>])->Result<Self,String> {
        let [batch,queries,labels]=target.relation_y.dims();let owners=batch*queries;
        let [old_batch,old_queries,old_labels]=self.relation_y.dims();let old_owners=old_batch*old_queries;
        let maximum=target.reference.maximum;
        if rows.len()!=owners||labels!=old_labels||maximum!=self.reference.maximum||self.no_relation!=target.no_relation {
            return Err("carried state shape mismatch".into());
        }
        if self.exact.is_some()||target.exact.is_some() { return Err("supplied slot fields cannot move between slot sets".into()); }
        for (owner,row) in rows.iter().enumerate() { if let Some(old)=*row {
            if old>=old_owners||self.reference.logical_slot(old).is_none()
                ||self.reference.logical_slot(old)!=target.reference.logical_slot(owner)
                ||self.reference.owner_documents[old]!=target.reference.owner_documents[owner] {
                return Err("a carried slot keeps its document and logical ID".into());
            }
            if self.relation_supports[old]!=target.relation_supports[owner] { return Err("a carried slot keeps its relation support".into()); }
            target.times[owner]=self.times[old];
        }}
        let device=target.relation_y.device();
        let index=int(rows.iter().map(|row|row.unwrap_or(0) as i32).collect(),[owners],&device);
        let carried=boolean(rows.iter().map(Option::is_some).collect(),[batch,queries,1],&device);
        target.relation_y=target.relation_y.clone().mask_where(carried.clone().expand([batch,queries,labels]),
            self.relation_y.clone().reshape([old_owners,labels]).select(0,index.clone()).reshape([batch,queries,labels]));
        target.endpoint_y=target.endpoint_y.clone().mask_where(carried.clone().unsqueeze_dim::<4>(2).expand([batch,queries,4,maximum]),
            self.endpoint_y.clone().reshape([old_owners,4*maximum]).select(0,index.clone()).reshape([batch,queries,4,maximum]));
        target.clean=target.clean.clone().mask_where(carried.expand([batch,queries,5]),
            self.clean.clone().reshape([old_owners,5]).select(0,index).reshape([batch,queries,5]));
        target.refresh()?;Ok(target)
    }
    pub fn noise_indices(&self)->Vec<usize> { self.times.clone() }
    pub fn field_times(&self)->Vec<[usize;5]> {
        self.times.iter().enumerate().map(|(owner,&time)|std::array::from_fn(|field|
            if self.exact.as_ref().is_some_and(|exact|exact.host[owner][field].is_some()) {0}else{time})).collect()
    }
    pub fn relation_y(&self)->Tensor<3> { self.relation_y.clone() }
    pub fn endpoint_y(&self)->Tensor<4> { self.endpoint_y.clone() }
    pub fn relation_log_z(&self)->Tensor<3> { self.relation_log.clone() }
    pub fn endpoint_log_z(&self)->Tensor<4> { self.endpoint_log.clone() }
    pub fn endpoint_z(&self)->Tensor<4> { self.endpoint_log.clone().exp() }
    pub fn endpoint_legal_mask(&self)->Tensor<4,Bool> {
        self.reference.legal.clone().unsqueeze_dim::<4>(2).expand([self.reference.batch,self.reference.queries,4,self.reference.maximum])
    }
    pub fn endpoint_inactive(&self,field:usize)->Tensor<3> {
        assert!(field<4);let [batch,queries,_,maximum]=self.endpoint_log.dims();
        self.endpoint_log.clone().slice([0..batch,0..queries,field..field+1,0..maximum]).reshape([batch,queries,maximum])
            .gather(2,self.reference.inactive_indices.clone()).exp()
    }
    /// Exact log likelihood factors of the state's Gaussian observations (design §7).
    /// Given the clean document the fields are corrupted independently and every centred
    /// clean vector has the same norm, so log q_j(Y_f | x) = (a_j/σ_j²)·Y_f(x) + c(Y_f)
    /// = log Z_f(x) + c'(Y_f): log Z is the exact likelihood up to a value-independent constant,
    /// zero information at H (Z uniform) and sharpening with the schedule.
    ///
    /// Relation `[B,Q,R]`: log Z_R − max log Z_R, zero at H and 0 at illegal values (the
    /// relation domain excludes them). Endpoints `[B,Q,4,N]` are applied only to positive
    /// relations, so each is taken relative to ⊥: log Z_f(v) − log Z_f(⊥). Dividing every
    /// outcome by Π_f Z_f(⊥) leaves EMPTY with its relation factor alone, which is the exact
    /// likelihood ratio. A point mass (supplied field) has Z_f(⊥)=0 and keeps log Z: a hard
    /// condition applied once.
    pub fn exact_log_likelihood(&self)->(Tensor<3>,Tensor<4>) {
        let relation=(self.relation_log.clone()-self.relation_log.clone().max_dim(2))
            .mask_fill(self.relation_legal.clone().bool_not(),0.0);
        let [batch,queries,_,_]=self.endpoint_log.dims();
        let index=self.reference.inactive_indices.clone().unsqueeze_dim::<4>(2).expand([batch,queries,4,1]);
        let inactive=self.endpoint_log.clone().gather(3,index);
        let reference=inactive.clone().mask_fill(inactive.is_inf(),0.0);
        (relation,self.endpoint_log.clone()-reference)
    }
    /// Relation EMPTY probability, distinct from each endpoint's inactive probability.
    pub fn inactive(&self)->Tensor<3> {
        let [batch,queries,_]=self.relation.dims();self.relation.clone().slice([0..batch,0..queries,self.no_relation..self.no_relation+1])
    }
    pub fn entropy(&self)->Tensor<3> {
        let [batch,queries,_,_]=self.endpoint_log.dims();
        let relation=(self.relation_log.clone().exp()*self.relation_log.clone().mask_fill(self.relation_log.clone().is_inf(),0.0)).sum_dim(2).neg();
        let endpoint=(self.endpoint_log.clone().exp()*self.endpoint_log.clone().mask_fill(self.endpoint_log.clone().is_inf(),0.0)).sum_dim(3).neg().reshape([batch,queries,4]);
        Tensor::cat(vec![relation,endpoint],2)
    }
    pub fn exact_indices(&self)->Option<Tensor<3,Int>> { self.exact.as_ref().map(|exact|exact.values.clone()) }
    pub fn exact_mask(&self)->Tensor<3,Bool> {
        self.exact.as_ref().map_or_else(||Tensor::full(self.progress.dims(),false,&self.relation.device()),|exact|exact.mask.clone())
    }
    /// D3 mixing weight of the denoiser query at the known noise level: (K − j_f)/K, the schedule's
    /// normalised MAP accuracy (design §7). 0 at H, 1 for supplied fields. (Z, j) already carry
    /// everything the state says, so no learned confidence gate.
    pub fn visibility(&self)->Tensor<3> { self.progress.clone().mask_fill(self.exact_mask(),1.0) }
    pub fn detached_for(&self,autodiff:bool)->Self {
        let mut result=self.clone();
        result.relation=convert3(self.relation.clone(),autodiff);result.token=self.token.clone().map(|x|convert3(x,autodiff));
        result.byte=convert4(self.byte.clone(),autodiff);result.relation_y=convert3(self.relation_y.clone(),autodiff);
        result.endpoint_y=convert4(self.endpoint_y.clone(),autodiff);result.relation_log=convert3(self.relation_log.clone(),autodiff);
        result.endpoint_log=convert4(self.endpoint_log.clone(),autodiff);result.time_features=convert3(self.time_features.clone(),autodiff);
        result.progress=convert3(self.progress.clone(),autodiff);result.relation_counts=convert3(self.relation_counts.clone(),autodiff);
        result.reference=self.reference.detached_for(autodiff);result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pointer::SourcePointerDocument;
    use dre_core::DocumentLayout;

    fn fixture(device:&Device,permuted:bool)->(SlotPlan,RelationDomains,FieldReference,Vec<Option<FieldAssignment>>) {
        let layout=DocumentLayout::one_document_per_row(&[2,1],2);
        let plan=SlotPlan::queries(&layout,&[vec![2],vec![1]]).unwrap();
        let plan=if permuted {plan.permute_slots(&[vec![1,0],vec![0]]).unwrap()}else{plan};
        let context=SourcePointerContext::new(&plan,Tensor::zeros([2,2,1],device),&[
            SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(0,2)]},
            SourcePointerDocument {row:1,document:0,first_token:0,text:"é",token_offsets:&[(0,2)]},
        ],Tensor::zeros([1],device)).unwrap();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let domains=RelationDomains::new(&plan,&[(0,0,vec![0,2,4]),(1,0,vec![1,4])],5,4,device).unwrap();
        let point=|token,byte_offset|PointerEndpoint {token,byte_offset};
        let a=Some(FieldAssignment {relation:0,endpoints:[point(0,0),point(1,2),point(context.none,0),point(0,1)]});
        let b=Some(FieldAssignment {relation:2,endpoints:[point(1,0),point(0,2),point(context.none,0),point(1,1)]});
        let c=Some(FieldAssignment {relation:1,endpoints:[point(0,0),point(0,2),point(context.none,0),point(0,0)]});
        let assignments=if permuted {vec![b,a,c,None]}else{vec![a,b,c,None]};
        (plan,domains,reference,assignments)
    }
    fn values<const D:usize>(value:Tensor<D>)->Vec<f32> {value.inner().to_data().try_to_vec_as::<f32>().unwrap()}
    fn close(actual:&[f32],expected:&[f32],tolerance:f32) {
        assert_eq!(actual.len(),expected.len());
        for (&a,&b) in actual.iter().zip(expected) {
            if a.is_finite()&&b.is_finite() {assert!((a-b).abs()<=tolerance*(1.0+b.abs()),"{a} != {b}");}
            else {assert_eq!(a,b);}
        }
    }
    #[test]
    fn canonical_support_deduplicates_aliases_and_keeps_none_inactive_distinct() {
        let device=Device::ndarray();let (plan,domains,reference,_)=fixture(&device,false);
        assert_eq!(reference.boundaries(0),[0,1,2]);assert_eq!(reference.endpoint_support_size(0),5);
        assert_eq!(reference.aliases(0,1).len(),2);
        assert_eq!(reference.canonical_index(0,PointerEndpoint {token:0,byte_offset:1}),reference.canonical_index(0,PointerEndpoint {token:1,byte_offset:1}));
        let hidden=FieldState::hidden(&plan,&domains,&reference,5,4).unwrap();
        close(&values(hidden.endpoint_inactive(0))[..3],&[0.2,0.2,0.25],1e-6);
        close(&values(hidden.inactive())[..3],&[1.0/3.0,1.0/3.0,0.5],1e-6);
        let entropy=values(hidden.entropy());close(&entropy[..5],&[(3.0f32).ln(),(5.0f32).ln(),(5.0f32).ln(),(5.0f32).ln(),(5.0f32).ln()],1e-6);
        for field in 0..4 {
            let sums=values(hidden.token[field].clone().sum_dim(2)+hidden.endpoint_inactive(field));
            close(&sums[..3],&[1.0;3],1e-6);
        }
        assert_eq!(hidden.time_features.dims(),[2,2,15]);
        assert_eq!(hidden.visibility().to_data().try_to_vec_as::<f32>().unwrap(),vec![0.0;20]);
    }
    #[test]
    fn corruption_and_bridges_follow_logical_slots_and_freeze_completed_owners() {
        let device=Device::ndarray();let (plan,domains,reference,assignments)=fixture(&device,false);
        let keys=vec![vec![17],vec![29]];let times=[3,8,5,STEPS];
        let mut state=FieldState::corrupt(&plan,&domains,&reference,5,4,&assignments,&times,&keys,11,7).unwrap();
        let assert_revisable=|state:&FieldState| {
            let relation=values(state.relation.clone());let endpoints=values(state.endpoint_z());
            for owner in 0..3 {
                assert!(state.times[owner]>0);
                assert!(state.relation_supports[owner].iter().filter(|&&value|relation[owner*5+value]>0.0).count()>=2,
                    "an unsupplied relation retains multiple positive legal probabilities");
                let n=reference.endpoint_support_size(owner);
                for field in 0..4 {
                    let start=(owner*4+field)*reference.maximum_support();
                    assert!(endpoints[start..start+n].iter().filter(|&&value|value>0.0).count()>=2,
                        "an unsupplied endpoint retains multiple positive legal probabilities");
                }
            }
        };
        let snapshot=|state:&FieldState| {
            let mut tensors=vec![state.relation.clone().to_data(),state.byte.clone().to_data(),state.time_features.clone().to_data(),
                state.relation_y.clone().to_data(),state.endpoint_y.clone().to_data(),state.relation_log.clone().to_data(),
                state.endpoint_log.clone().to_data(),state.relation_legal.clone().to_data(),state.relation_counts.clone().to_data(),
                state.progress.clone().to_data(),state.clean.clone().to_data()];
            tensors.extend(state.token.iter().map(|value|value.clone().to_data()));
            (state.times.clone(),tensors)
        };
        assert_revisable(&state);
        state.bridge(&[None,None,None,None],&reference,&times,&[],0,0).unwrap();
        state.bridge(&[None,None,None,None],&reference,&[3,8,5,usize::MAX],&[],0,0).unwrap();
        assert!(state.bridge(&[None,None,None,None],&reference,&times[..3],&[],0,0).is_err());
        assert!(state.bridge(&[None,None,None,None],&reference,&[4,8,5,STEPS],&[],0,0).is_err());
        assert!(state.bridge(&[None,None,None,None],&reference,&[3,STEPS+1,5,STEPS],&[],0,0).is_err());
        let (permuted,pdomains,pref,passignments)=fixture(&device,true);
        let other=FieldState::corrupt(&permuted,&pdomains,&pref,5,4,&passignments,&[8,3,5,STEPS],&keys,11,7).unwrap();
        let a=values(state.endpoint_y());let b=values(other.endpoint_y());let width=4*reference.maximum_support();
        close(&a[..width],&b[width..2*width],0.0);close(&a[width..2*width],&b[..width],0.0);
        let before=snapshot(&state);
        let mut without_noop=state.clone();
        state.bridge(&[None,None,None,None],&reference,&times,&[],91,91).unwrap();
        assert_eq!(snapshot(&state),before,"equal times freeze every master and derived state tensor");
        state.bridge(&assignments,&reference,&[3,7,5,STEPS],&keys,13,8).unwrap();
        without_noop.bridge(&assignments,&reference,&[3,7,5,STEPS],&keys,13,8).unwrap();
        assert_eq!(snapshot(&state),snapshot(&without_noop),"a no-op cannot alter later Gaussian draws");
        assert_revisable(&state);
        close(&values(state.endpoint_y())[..width],&a[..width],0.0);
        let logs=values(state.endpoint_log_z());let master=values(state.endpoint_y());
        for owner in 0..3 {let n=reference.endpoint_support_size(owner);let time=state.noise_indices()[owner];let row=schedule(n).unwrap().rows[time];
            for field in 0..4 {
                let start=(owner*4+field)*reference.maximum_support();let log=&logs[start..start+n];let mean=log.iter().sum::<f32>()/n as f32;
                for value in 0..n {assert!(log[value].is_finite());let inverse=(row.variance/row.a) as f32*(log[value]-mean);
                    assert!((inverse-master[start+value]).abs()<2e-5);}
            }
        }
    }
    #[test]
    fn supplied_fields_are_exact_and_empty_reconstruction_ignores_endpoint_aliases() {
        let device=Device::ndarray();let (plan,domains,reference,mut assignments)=fixture(&device,false);
        let constraint=FieldConstraint {values:assignments[0].clone().unwrap(),known:[false,true,false,false,false]};
        let mut state=FieldState::hidden(&plan,&domains,&reference,5,4).unwrap()
            .with_supplied(&[Some(constraint.clone()),None,None,None],&reference,&domains).unwrap();
        assert_eq!(state.exact_mask().dims(),[2,2,5]);
        assert_eq!(state.field_times()[0],[STEPS,0,STEPS,STEPS,STEPS]);
        assert_eq!(state.field_times()[1],[STEPS;5]);
        close(&values(state.time_features.clone())[3..6],&[0.0,1.0,0.0],0.0);
        assert_eq!(values(state.visibility())[1],1.0);
        assert_eq!(values(state.entropy())[1],0.0);
        let mut contradictory=constraint;contradictory.known[0]=true;contradictory.values.relation=4;
        assert!(state.clone().with_supplied(&[Some(contradictory),None,None,None],&reference,&domains).is_err());
        assignments[1]=Some(FieldAssignment {relation:4,endpoints:[PointerEndpoint {token:usize::MAX,byte_offset:usize::MAX};4]});
        state.bridge(&assignments,&reference,&[0,0,0,STEPS],&[vec![17],vec![29]],11,9).unwrap();
        assert_eq!(values(state.endpoint_inactive(0))[1],1.0);
        assert_eq!(values(state.inactive())[1],1.0);
        assert_eq!(values(state.endpoint_inactive(0))[0],0.0);
    }
    // Host f32 uses round-to-nearest (half an ULP). Vulkan does not request RTE:
    // its implementation-defined rounding permits <=1 full ULP of error.
    // Keep the two units explicit; no GPU bound assumes host rounding mode.
    const CPU_UNIT_ROUNDOFF:f64=1.0/16777216.0;
    const GPU_UNIT_ROUNDOFF:f64=1.0/8388608.0;
    fn gamma(unit_roundoff:f64,operations:usize)->f64 {
        let product=operations as f64*unit_roundoff;assert!(product<1.0);product/(1.0-product)
    }
    fn gpu_gamma(operations:usize)->f64 {gamma(GPU_UNIT_ROUNDOFF,operations)}
    fn cpu_gamma(operations:usize)->f64 {gamma(CPU_UNIT_ROUNDOFF,operations)}
    fn gamma64(operations:usize)->f64 {gamma(f64::EPSILON/2.0,operations)}
    fn ideal_normal(stream:[u32;2],coordinate:usize)->(f64,f64) {
        // Reconstruct the exact open midpoint uniforms independently of the f32
        // oracle. Evaluate the original Box--Muller map, not the v2 approximation.
        let mix=|mut x:u32| {
            x=(x^(x>>16)).wrapping_mul(0x7feb352d);
            x=(x^(x>>15)).wrapping_mul(0x846ca68b);x^(x>>16)
        };
        let counter=coordinate as u32;
        let first=mix(stream[0]^mix(counter.wrapping_mul(2)));
        let second=mix(stream[1]^mix(counter.wrapping_mul(2).wrapping_add(1)));
        let u=((first>>9) as f64+0.5)/8388608.0;
        let v=((second>>9) as f64+0.5)/8388608.0;
        let radius=(-2.0*u.ln()).sqrt();
        (radius*(std::f64::consts::TAU*v).cos(),radius)
    }
    fn centered_noise_reference(stream:[u32;2],coordinates:&[usize],width:usize)->(Vec<f32>,Vec<f64>) {
        let n=coordinates.len();assert!(n>0&&n<=1<<24);
        let mut cpu=vec![0.0f32;width];let mut ideal=vec![0.0f64;width];let mut raw_error=vec![0.0f64;width];
        let mut cpu_sum=0.0f32;let mut ideal_sum=0.0f64;
        let mut ideal_absolute_sum=0.0;let mut gpu_absolute_sum=0.0;let mut raw_error_sum=0.0;
        for &coordinate in coordinates {
            cpu[coordinate]=crate::gpu_diffusion_noise::normal_oracle(stream,coordinate);
            let (value,radius)=ideal_normal(stream,coordinate);ideal[coordinate]=value;
            // Vulkan 1.4.368, precision-operation Table 116:
            // https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#spirvenv-precision-operation
            // cos has absolute error <= 2^-11 ONLY on [-pi,pi]. The v2 signed
            // angle stays inside that interval; v-.5 is exact for these uniforms.
            // All following gamma bounds use the full-ULP GPU unit above.
            // For u>=.5, z has gamma6 error, z^2 gamma13. The positive degree-7
            // Horner polynomial costs at most 91+1+14+6+1 = 113 GPU units of
            // roundoff, and its relative omitted tail is <1.6e-9, so gamma128
            // bounds log. For u<.5 native log is <=3 ULP (<=3 GPU units relative).
            // Half the log error plus sqrt's inherited 2-ULP inverse-sqrt and
            // 2.5-ULP division error fits gamma74. The rounded TAU and angle
            // contribute at most pi*gamma2 absolute phase error. Cos is
            // 1-Lipschitz in its argument. Radius, phase, final multiplication
            // and their cross terms (including f64 reference rounding) fit
            // gamma256. This bound is derived, not fitted to a device residual.
            raw_error[coordinate]=radius*(1.0/2048.0+gpu_gamma(256));
            cpu_sum+=cpu[coordinate];ideal_sum+=value;ideal_absolute_sum+=value.abs();
            gpu_absolute_sum+=value.abs()+raw_error[coordinate];raw_error_sum+=raw_error[coordinate];
        }
        let cpu_mean=cpu_sum/n as f32;let ideal_mean=ideal_sum/n as f64;
        // The GPU adds legal coordinates in ascending order. Its count is exact
        // up to 2^24, so no padded entries or count-rounding term enters here.
        // gamma(n-1)*sum|raw| bounds the ordered sum; include the f64 sum's
        // rounding too. A 2.5-ULP normal division is <=2.5 GPU units relative,
        // conservatively enclosed by gamma5. Finally bound the centered
        // subtraction's absolute error using the full-ULP GPU arithmetic unit.
        let sum_error=gpu_gamma(n-1)*gpu_absolute_sum+gamma64(n)*ideal_absolute_sum;
        let mut mean_error=(raw_error_sum+sum_error)/n as f64;
        mean_error+=gpu_gamma(5)*(ideal_mean.abs()+mean_error);
        let mut error=vec![0.0f64;width];
        for &coordinate in coordinates {
            cpu[coordinate]-=cpu_mean;
            let centered_ideal=ideal[coordinate]-ideal_mean;
            let subtraction_error=gpu_gamma(1)*(ideal[coordinate].abs()+raw_error[coordinate]+ideal_mean.abs()+mean_error);
            // Triangle inequality includes the ACTUAL CPU ordered-f32 reference
            // error, not an assumption that the f32 oracle is the ideal normal.
            error[coordinate]=raw_error[coordinate]+mean_error+subtraction_error
                +(f64::from(cpu[coordinate])-centered_ideal).abs();
        }
        (cpu,error)
    }
    struct ParityField {
        owner:usize,field:usize,coordinates:Vec<usize>,selected:usize,identity:Option<(u64,usize)>,
    }
    struct ParityAxis { width:usize,fields:Vec<ParityField> }
    struct ParityStep {
        mean:Vec<f32>,noise:Vec<f32>,noise_error:Vec<f64>,a:Vec<f32>,b:Vec<f32>,sigma:Vec<f32>,
    }
    impl ParityAxis {
        fn new(state:&FieldState,assignments:&[Option<FieldAssignment>],keys:&[Vec<u64>],endpoint:bool)->Self {
            let width=if endpoint {state.reference.maximum}else{state.relation_y.dims()[2]};
            let mut fields=Vec::new();
            for owner in 0..state.times.len() {
                let identity=state.reference.owner_document(owner).map(|(row,document)|
                    (keys[row][document],state.reference.logical_slot(owner).unwrap()));
                let selected=identity.map(|_|state.canonical_assignment(owner,assignments[owner].as_ref().unwrap()).unwrap());
                for field in if endpoint {1..5}else{0..1} {
                    let mut coordinates=if field==0 {state.relation_supports[owner].as_ref().clone()}
                        else if identity.is_some() {(0..state.reference.endpoint_support_size(owner)).collect()}
                        else {vec![state.reference.inactive_index(owner)]};
                    coordinates.sort_unstable();
                    fields.push(ParityField {owner,field,coordinates,selected:selected.map_or(0,|values|values[field]),identity});
                }
            }
            Self {width,fields}
        }
        fn legal(&self)->Vec<bool> {
            let mut legal=vec![false;self.fields.len()*self.width];
            for (row,field) in self.fields.iter().enumerate() {
                for &coordinate in &field.coordinates {legal[row*self.width+coordinate]=true;}
            }
            legal
        }
        fn exact(&self)->Vec<bool> {
            let mut exact=vec![true;self.fields.len()*self.width];
            for (row,field) in self.fields.iter().enumerate() {
                if field.identity.is_some()&&field.coordinates.len()>1 {
                    for &coordinate in &field.coordinates {exact[row*self.width+coordinate]=false;}
                }
            }
            exact
        }
        fn step(&self,sources:&[usize],destinations:&[usize],seed:u64,purpose:usize,direct:bool)->ParityStep {
            let rows=self.fields.len();let size=rows*self.width;
            let mut step=ParityStep {mean:vec![0.0;size],noise:vec![0.0;size],noise_error:vec![0.0;size],
                a:vec![0.0;rows],b:vec![0.0;rows],sigma:vec![0.0;rows]};
            for (row,field) in self.fields.iter().enumerate() {
                let Some((occurrence,logical_slot))=field.identity else {continue;};
                let n=field.coordinates.len();let destination=destinations[field.owner];let source=sources[field.owner];
                let grid=schedule(n).unwrap();
                let (a,b,variance)=if n==1 {(0.0,0.0,0.0)}
                    else if direct {
                        if destination==STEPS {(0.0,0.0,0.0)}
                        else {let at=grid.rows[destination];(0.0,at.a,at.variance)}
                    } else {let bridge=grid.bridge(source,destination).unwrap();(bridge.a,bridge.b,bridge.variance)};
                step.a[row]=a as f32;step.b[row]=b as f32;step.sigma[row]=variance.sqrt() as f32;
                for &coordinate in &field.coordinates {
                    step.mean[row*self.width+coordinate]=(if coordinate==field.selected {1.0f32}else{0.0})-1.0/n as f32;
                }
                if variance>0.0 {
                    let stream=crate::gpu_diffusion_noise::stream(seed,occurrence,logical_slot,field.field,
                        if direct {STEPS+1}else{source},destination,purpose);
                    let (noise,error)=centered_noise_reference(stream,&field.coordinates,self.width);
                    step.noise[row*self.width..(row+1)*self.width].copy_from_slice(&noise);
                    step.noise_error[row*self.width..(row+1)*self.width].copy_from_slice(&error);
                }
            }
            step
        }
    }
    impl ParityStep {
        fn propagate(&self,width:usize,previous:&[f64])->Vec<f64> {
            assert_eq!(previous.len(),self.noise_error.len());
            previous.iter().zip(&self.noise_error).enumerate().map(|(index,(&old,&noise))| {
                let row=index/width;
                // The shared affine map is A*previous+B*mean+sigma*noise.
                // B and the clean mean are identical inputs; only A*previous
                // and sigma*noise propagate Gaussian disagreement. gamma5
                // also covers rounding of those input perturbations through
                // three multiplies and two adds. Original residual criteria
                // still cover arithmetic independent of the Gaussian inputs.
                (1.0+gpu_gamma(5))*(f64::from(self.a[row]).abs()*old+f64::from(self.sigma[row]).abs()*noise)
            }).collect()
        }
    }
    fn shared_noise_affine<const D:usize>(device:&Device,axis:&ParityAxis,shape:[usize;D],scalar_shape:[usize;D],
        steps:[&ParityStep;2]) {
        let cpu=Device::ndarray();let legal=axis.legal();let exact=axis.exact();let size=legal.len();
        let mut actual=Tensor::zeros(shape,device);let mut expected=Tensor::zeros(shape,&cpu);
        let mut ideal=vec![0.0f64;size];let mut gpu_enclosure=vec![0.0f64;size];let mut cpu_enclosure=vec![0.0f64;size];
        for (step_index,step) in steps.into_iter().enumerate() {
            // Both backends receive the SAME host f32 mean, coefficients and
            // centered noise, and execute the actual production helper. No
            // native Gaussian-function allowance is permitted in this check.
            actual=gaussian_affine(actual,float(step.mean.clone(),shape,device),float(step.noise.clone(),shape,device),
                float(step.a.clone(),scalar_shape,device),float(step.b.clone(),scalar_shape,device),
                float(step.sigma.clone(),scalar_shape,device),boolean(legal.clone(),shape,device));
            expected=gaussian_affine(expected,float(step.mean.clone(),shape,&cpu),float(step.noise.clone(),shape,&cpu),
                float(step.a.clone(),scalar_shape,&cpu),float(step.b.clone(),scalar_shape,&cpu),
                float(step.sigma.clone(),scalar_shape,&cpu),boolean(legal.clone(),shape,&cpu));
            let gpu_values=values(actual.clone());let cpu_values=values(expected.clone());
            let mut maximum_difference=0.0f64;
            for index in 0..size {
                if exact[index] {assert_eq!(gpu_values[index],0.0);assert_eq!(cpu_values[index],0.0);continue;}
                let row=index/axis.width;let a=f64::from(step.a[row]);let b=f64::from(step.b[row]);
                let sigma=f64::from(step.sigma[row]);let mean=f64::from(step.mean[index]);let noise=f64::from(step.noise[index]);
                let exact_products=(b*mean).abs()+(sigma*noise).abs();
                let gpu_condition=a.abs()*(ideal[index].abs()+gpu_enclosure[index])+exact_products;
                let cpu_condition=a.abs()*(ideal[index].abs()+cpu_enclosure[index])+exact_products;
                let next=a*ideal[index]+b*mean+sigma*noise;
                // Three products plus two additions give gamma5 times the
                // absolute product sum. Vulkan's vendor path marks FAdd/FSub/
                // FMul NoContraction, but does NOT enforce RTE: use its full-ULP
                // unit, separately from the host's half-ULP RTE unit. Propagate
                // each backend's own previous enclosure and account for the
                // five f64 reference operations separately. A direct backend
                // comparison needs BOTH errors, not either single enclosure.
                let gpu_bound=a.abs()*gpu_enclosure[index]+(gpu_gamma(5)+gamma64(5))*gpu_condition;
                let cpu_bound=a.abs()*cpu_enclosure[index]+(cpu_gamma(5)+gamma64(5))*cpu_condition;
                let cpu_error=(f64::from(cpu_values[index])-next).abs();
                let gpu_error=(f64::from(gpu_values[index])-next).abs();
                let difference=(f64::from(gpu_values[index])-f64::from(cpu_values[index])).abs();
                assert!(cpu_error<=cpu_bound,"host-noise CPU rank {D} step {step_index} coordinate {index}: {cpu_error} > {cpu_bound}");
                assert!(gpu_error<=gpu_bound,"host-noise GPU rank {D} step {step_index} coordinate {index}: {gpu_error} > {gpu_bound}");
                assert!(difference<=gpu_bound+cpu_error,"host-noise backend difference exceeds both affine errors");
                maximum_difference=maximum_difference.max(difference);ideal[index]=next;
                gpu_enclosure[index]=gpu_bound;cpu_enclosure[index]=cpu_bound;
            }
            eprintln!("identical-host-noise affine rank {D} step {step_index}: max CPU/GPU difference={maximum_difference:e}");
        }
    }
    struct GpuParityBudget {
        relation_exact:Vec<bool>,endpoint_exact:Vec<bool>,direct_relation:Vec<f64>,direct_endpoint:Vec<f64>,
        bridge_relation:Vec<f64>,bridge_endpoint:Vec<f64>,endpoint_log:Vec<f64>,
    }
    impl GpuParityBudget {
        fn new(device:&Device,state:&FieldState,assignments:&[Option<FieldAssignment>],keys:&[Vec<u64>],
            times:&[usize],destinations:&[usize])->Self {
            let relation=ParityAxis::new(state,assignments,keys,false);let endpoint=ParityAxis::new(state,assignments,keys,true);
            let hidden=vec![STEPS;times.len()];
            let rd=relation.step(&hidden,times,11,7,true);let ed=endpoint.step(&hidden,times,11,7,true);
            let rb=relation.step(times,destinations,19,8,false);let eb=endpoint.step(times,destinations,19,8,false);
            let [batch,queries,labels]=state.relation_y.dims();let maximum=state.reference.maximum;
            shared_noise_affine(device,&relation,[batch,queries,labels],[batch,queries,1],[&rd,&rb]);
            shared_noise_affine(device,&endpoint,[batch,queries,4,maximum],[batch,queries,4,1],[&ed,&eb]);
            let direct_relation=rd.propagate(relation.width,&vec![0.0;rd.noise.len()]);
            let direct_endpoint=ed.propagate(endpoint.width,&vec![0.0;ed.noise.len()]);
            let bridge_relation=rb.propagate(relation.width,&direct_relation);
            let bridge_endpoint=eb.propagate(endpoint.width,&direct_endpoint);
            let mut endpoint_log=vec![0.0;bridge_endpoint.len()];
            for (row,field) in endpoint.fields.iter().enumerate() {
                let n=field.coordinates.len();let time=destinations[field.owner];
                if field.identity.is_none()||n==1||time==0||time==STEPS {continue;}
                let at=schedule(n).unwrap().rows[time];let coefficient=f64::from((at.a/at.variance) as f32);
                let maximum_error=bridge_endpoint[row*maximum..(row+1)*maximum].iter().copied().fold(0.0,f64::max);
                // log-softmax has infinity-norm Lipschitz constant 2:
                // |delta log Z_i| <= 2*(a/variance)*max_j |delta Y_j|.
                // Use the actual uploaded f32 coefficient; gamma1 covers the
                // extra rounding of scaling a perturbed input. Its independent
                // arithmetic residual remains the original 8e-6 criterion.
                for &coordinate in &field.coordinates {
                    endpoint_log[row*maximum+coordinate]=2.0*coefficient*(1.0+gpu_gamma(1))*maximum_error;
                }
            }
            Self {relation_exact:relation.exact(),endpoint_exact:endpoint.exact(),direct_relation,direct_endpoint,
                bridge_relation,bridge_endpoint,endpoint_log}
        }
    }
    fn close_gpu(actual:&[f32],expected:&[f32],residual:f32,allowance:&[f64],exact:&[bool]) {
        assert_eq!(actual.len(),expected.len());assert_eq!(actual.len(),allowance.len());assert_eq!(actual.len(),exact.len());
        for (index,(&a,&b)) in actual.iter().zip(expected).enumerate() {
            // Illegal coordinates and every padded owner remain EXACT, rather
            // than receiving either the relative residual or a noise allowance.
            if exact[index]||!a.is_finite()||!b.is_finite() {assert_eq!(a,b,"coordinate {index}");}
            else {
                let difference=(f64::from(a)-f64::from(b)).abs();
                let limit=f64::from(residual)*(1.0+f64::from(b).abs())+allowance[index];
                assert!(difference<=limit,"coordinate {index}: {a} != {b}; error {difference}, residual-plus-derived limit {limit}");
            }
        }
    }
    fn device_parity(device:&Device) {
        let cpu=Device::ndarray();let (plan,domains,reference,assignments)=fixture(device,false);
        let (cplan,cdomains,creference,cassignments)=fixture(&cpu,false);let keys=vec![vec![17],vec![29]];
        let times=[3,8,5,STEPS];let destinations=[2,6,4,STEPS];
        let mut expected=FieldState::corrupt(&cplan,&cdomains,&creference,5,4,&cassignments,&times,&keys,11,7).unwrap();
        // Only the GPU test receives the native-function bound. Cube CPU keeps
        // its existing f32-oracle parity assertions and tolerances unchanged.
        let gpu=if device==&Device::cpu() {None}
            else {Some(GpuParityBudget::new(device,&expected,&cassignments,&keys,&times,&destinations))};
        let mut actual=FieldState::corrupt(&plan,&domains,&reference,5,4,&assignments,&times,&keys,11,7).unwrap();
        if let Some(budget)=&gpu {
            close_gpu(&values(actual.relation_y()),&values(expected.relation_y()),2e-6,&budget.direct_relation,&budget.relation_exact);
            close_gpu(&values(actual.endpoint_y()),&values(expected.endpoint_y()),2e-6,&budget.direct_endpoint,&budget.endpoint_exact);
        } else {
            close(&values(actual.relation_y()),&values(expected.relation_y()),2e-6);
            close(&values(actual.endpoint_y()),&values(expected.endpoint_y()),2e-6);
        }
        actual.bridge(&assignments,&reference,&destinations,&keys,19,8).unwrap();
        expected.bridge(&cassignments,&creference,&destinations,&keys,19,8).unwrap();
        if let Some(budget)=&gpu {
            close_gpu(&values(actual.relation_y()),&values(expected.relation_y()),4e-6,&budget.bridge_relation,&budget.relation_exact);
            close_gpu(&values(actual.endpoint_y()),&values(expected.endpoint_y()),4e-6,&budget.bridge_endpoint,&budget.endpoint_exact);
            close_gpu(&values(actual.endpoint_log_z()),&values(expected.endpoint_log_z()),8e-6,&budget.endpoint_log,&budget.endpoint_exact);
        } else {
            close(&values(actual.relation_y()),&values(expected.relation_y()),4e-6);
            close(&values(actual.endpoint_y()),&values(expected.endpoint_y()),4e-6);
            close(&values(actual.endpoint_log_z()),&values(expected.endpoint_log_z()),8e-6);
        }
    }
    #[test] fn gaussian_direct_and_bridge_match_cpu_oracle_on_cube_cpu() {
        device_parity(&Device::cpu());
        crate::triplet_head::tests::counted_draw_and_bridge_noop(&Device::cpu());
    }
    #[test]
    #[ignore="GPU backend; requires DRE_TEST_GPU=1"]
    fn gaussian_direct_and_bridge_match_cpu_oracle_on_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));device_parity(&dre_core::gpu_device());
    }
    /// Design §5.1 reversal with the exact evidence of `exact_log_likelihood`: an exact denoiser
    /// (a four-outcome data law times the state likelihood, enumerated on the host) run through
    /// the twelve Gaussian bridges must return the forward joint law of (X, S_1). Two forward
    /// identities are checked: the clean marginal, and §4.2's calibration of S_1 under the
    /// uniform prior, P(argmax Z_f(S_1) != X_f) = (1-1/n)/K for every field. The former learned
    /// tilt at its measured values (κ 0.51/0.40, visibility 0.25) is the negative control: its
    /// final draw ignores S_1, so the second identity fails.
    #[test]
    fn exact_state_likelihood_reverses_the_forward_law_cpu() {
        let device=Device::ndarray();let slots=256;let repeats=10;
        let layout=DocumentLayout::one_document_per_row(&[2],2);
        let plan=SlotPlan::queries(&layout,&[vec![slots]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,1],&device),&[
            SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        ],Tensor::zeros([1],&device)).unwrap();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let domains=RelationDomains::all(&plan,3,2,&device);
        let point=|token,byte_offset|PointerEndpoint {token,byte_offset};let none=point(context.none,0);
        let law=[(0.35,FieldAssignment {relation:2,endpoints:[point(0,0);4]}),
            (0.30,FieldAssignment {relation:0,endpoints:[point(0,0),point(0,1),point(0,1),point(1,1)]}),
            (0.20,FieldAssignment {relation:0,endpoints:[point(1,0),point(1,1),point(0,0),none]}),
            (0.15,FieldAssignment {relation:1,endpoints:[point(0,0),point(1,1),none,point(0,1)]})];
        let support=reference.endpoint_support_size(0);let maximum=reference.maximum_support();
        assert_eq!(support,5,"three boundaries, NONE and inactive");
        let canonical=law.iter().map(|(_,x)|if x.relation==2 {[2,reference.inactive_index(0),reference.inactive_index(0),
            reference.inactive_index(0),reference.inactive_index(0)]} else {
            let e=|field:usize|reference.canonical_index(0,x.endpoints[field]).unwrap();[x.relation,e(0),e(1),e(2),e(3)]}).collect::<Vec<_>>();
        type Tilt<'a>=&'a dyn Fn(&FieldState)->(Vec<f32>,Vec<f32>);
        let run=|tilt:Tilt<'_>|{
            let mut counts=[0usize;4];let mut errors=[0usize;5];
            for repeat in 0..repeats {
                let keys=vec![vec![1000+repeat as u64]];
                let mut state=FieldState::hidden(&plan,&domains,&reference,3,2).unwrap();
                for call in 0..STEPS {
                    let time=STEPS-call;let (relation,endpoint)=tilt(&state);
                    let draws=(0..slots).map(|owner|{
                        let logs=canonical.iter().zip(&law).map(|(x,(p,_))|{
                            let mut log=f64::ln(*p)+relation[owner*3+x[0]] as f64;
                            if x[0]!=2 {for field in 0..4 {log+=endpoint[(owner*4+field)*maximum+x[field+1]] as f64;}}
                            log
                        }).collect::<Vec<_>>();
                        let top=logs.iter().copied().fold(f64::NEG_INFINITY,f64::max);
                        let weights=logs.iter().map(|log|(log-top).exp()).collect::<Vec<_>>();
                        let mut u=crate::triplet::indexed_uniform(7,keys[0][0],time,owner,0,0) as f64*weights.iter().sum::<f64>();
                        weights.iter().position(|w|{u-=w;u<0.0}).unwrap_or(weights.len()-1)
                    }).collect::<Vec<_>>();
                    if time>1 {
                        let assignments=draws.iter().map(|&draw|Some(law[draw].1.clone())).collect::<Vec<_>>();
                        state.bridge(&assignments,&reference,&vec![time-1;slots],&keys,11,repeat).unwrap();
                        continue;
                    }
                    let relation=values(state.relation_log_z());let endpoint=values(state.endpoint_log_z());
                    let argmax=|row:&[f32]|row.iter().enumerate().fold(0,|best,(index,&value)|if value>row[best]{index}else{best});
                    for (owner,&draw) in draws.iter().enumerate() {
                        counts[draw]+=1;let x=canonical[draw];
                        errors[0]+=usize::from(argmax(&relation[owner*3..owner*3+3])!=x[0]);
                        for field in 0..4 {let start=(owner*4+field)*maximum;
                            errors[field+1]+=usize::from(argmax(&endpoint[start..start+support])!=x[field+1]);}
                    }
                }
            }
            (counts,errors)
        };
        let total=(slots*repeats) as f64;
        let deviation=|count:usize,p:f64|(count as f64/total-p)/(p*(1.0-p)/total).sqrt();
        let error_rate=|n:usize|(1.0-1.0/n as f64)/STEPS as f64;
        let (counts,errors)=run(&|state|{let (r,e)=state.exact_log_likelihood();(values(r),values(e))});
        for (count,(p,_)) in counts.iter().zip(&law) {assert!(deviation(*count,*p).abs()<4.5,"clean law {counts:?}");}
        for (field,&error) in errors.iter().enumerate() {
            let p=error_rate(if field==0 {3} else {support});
            assert!(deviation(error,p).abs()<4.5,"field {field}: S_1 MAP errors {errors:?} against forward {p}");
        }
        let (_,learned)=run(&|state|{
            let relation=values(state.relation.clone().sub_scalar(1.0).mul_scalar(0.51*0.25));
            let inactive=Tensor::cat((0..4).map(|field|state.endpoint_inactive(field).unsqueeze_dim::<4>(2)).collect(),2);
            (relation,values((state.endpoint_z()-inactive).mul_scalar(0.40*0.25)))
        });
        assert!(deviation(learned[0],error_rate(3))>10.0,"the former tilt ignores S_1: {learned:?}");
    }
    /// Design §7, the local inequality of the self-conditioning surrogate: for any fixed previous
    /// input m̂, a normalised denoiser P(X | S_j, m̂) gives KL(q(S_{j-1} | S_j, X) || Σ_z P(z | S_j, m̂)
    /// q(S_{j-1} | S_j, z)) <= -log P(X | S_j, m̂), and also <= Σ_z P(z | S_j, m̂) D_{Xz} (convexity).
    /// Host f64 on one slot (relation support 3, endpoint support 5), Monte Carlo over S_{j-1} with
    /// exact Gaussian log ratios. It does not prove the trajectory bound of the recursive extractor.
    #[test]
    fn self_conditioned_denoiser_keeps_the_direct_bound_cpu() {
        let supports=[3usize,5,5,5,5];
        let outcomes:[[usize;5];4]=[[2,4,4,4,4],[0,0,1,1,2],[0,1,2,0,3],[1,0,2,3,1]];let law=[0.35,0.30,0.20,0.15];
        let clean=1;let samples=20000;
        let mut counter=0usize;
        let mut normal=|key:u64|{counter+=1;let u=(crate::triplet::indexed_uniform(5,key,counter,0,0,0) as f64).max(1e-12);
            let v=crate::triplet::indexed_uniform(5,key,counter,0,0,1) as f64;(-2.0*u.ln()).sqrt()*(std::f64::consts::TAU*v).cos()};
        let centred=|values:Vec<f64>|{let mean=values.iter().sum::<f64>()/values.len() as f64;values.into_iter().map(|v|v-mean).collect::<Vec<_>>()};
        let mean=|n:usize,x:usize|(0..n).map(|v|if v==x {1.0-1.0/n as f64} else {-1.0/n as f64}).collect::<Vec<_>>();
        for (time,previous) in [(2usize,[0.7,0.1,0.1,0.1]),(6,[0.05,0.05,0.85,0.05]),(STEPS,[0.25;4])] {
            // S_j ~ q_j(. | X); the likelihood of each outcome is Π_f Z_f, as in `exact_log_likelihood`.
            let state=supports.iter().enumerate().map(|(field,&n)|{let row=schedule(n).unwrap().rows[time];
                let noise=centred((0..n).map(|_|normal(field as u64)).collect());
                mean(n,outcomes[clean][field]).iter().zip(noise).map(|(m,e)|row.a*m+row.sigma()*e).collect::<Vec<_>>()}).collect::<Vec<_>>();
            let likelihood=|x:&[usize;5]|supports.iter().enumerate().map(|(field,&n)|{let row=schedule(n).unwrap().rows[time];
                if time==STEPS {0.0} else {row.a/row.variance*state[field][x[field]]}}).sum::<f64>();
            let logs=outcomes.iter().zip(law).zip(previous).map(|((x,p),m):((&[usize;5],f64),f64)|p.ln()+likelihood(x)+(0.2+m).ln()).collect::<Vec<_>>();
            let top=logs.iter().copied().fold(f64::NEG_INFINITY,f64::max);let total=logs.iter().map(|l|(l-top).exp()).sum::<f64>();
            let posterior=logs.iter().map(|l|(l-top).exp()/total).collect::<Vec<_>>();
            let bridges=supports.iter().map(|&n|schedule(n).unwrap().bridge(time,time-1).unwrap()).collect::<Vec<_>>();
            let (mut sum,mut square)=(0.0,0.0);
            for sample in 0..samples {
                let next=supports.iter().enumerate().map(|(field,&n)|{let bridge=bridges[field];
                    let noise=centred((0..n).map(|_|normal(100+sample as u64)).collect());
                    (0..n).map(|v|bridge.a*state[field][v]+bridge.b*mean(n,outcomes[clean][field])[v]+bridge.variance.sqrt()*noise[v]).collect::<Vec<_>>()}).collect::<Vec<_>>();
                let ratio=|z:&[usize;5]|supports.iter().enumerate().map(|(field,&n)|{let bridge=bridges[field];
                    let distance=|x:usize|(0..n).map(|v|{let m=bridge.a*state[field][v]+bridge.b*mean(n,x)[v];(next[field][v]-m).powi(2)}).sum::<f64>();
                    -(distance(z[field])-distance(outcomes[clean][field]))/(2.0*bridge.variance)}).sum::<f64>();
                let value=-outcomes.iter().zip(&posterior).map(|(z,p)|p*ratio(z).exp()).sum::<f64>().ln();
                sum+=value;square+=value*value;
            }
            let kl=sum/samples as f64;let error=((square/samples as f64-kl*kl)/samples as f64).sqrt();
            let nll=-posterior[clean].ln();
            let convex=outcomes.iter().zip(&posterior).map(|(z,p)|p*(0..5).filter(|&f|z[f]!=outcomes[clean][f])
                .map(|f|bridges[f].b*bridges[f].b/bridges[f].variance).sum::<f64>()).sum::<f64>();
            assert!(kl> -4.5*error,"j={time}: KL estimate {kl} below zero");
            assert!(kl<=nll+4.5*error,"j={time}: KL {kl} exceeds -log P(X | S_j, m̂) = {nll}");
            assert!(kl<=convex+4.5*error,"j={time}: KL {kl} exceeds the convex bound {convex}");
        }
    }
}
