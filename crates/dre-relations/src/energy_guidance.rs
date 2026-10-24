//! Factorized FP32 graph energy and optional first-order guidance (spec §7.1, §8.1).
//! Pair features already contain both entity vectors and immutable document context.
use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, activation::{softmax, softplus}};
use rand::Rng;
use crate::plan::{SlotPlan, boolean, int};

/// Each term contributes to one or two output rows. The CSR lists retain every occurrence;
/// the two destinations give its adjoint without atomics or saved floating-point values.
#[derive(Debug, Clone)]
struct IncidentReduction {
    offsets: Tensor<1, Int>,
    indices: Tensor<1, Int>,
    destinations: Tensor<2, Int>,
    rows: usize,
    terms: usize,
}

impl IncidentReduction {
    fn new(rows:usize, destinations:&[(usize,Option<usize>)], device:&Device)->Self{
        let terms=destinations.len();
        assert!(rows<=i32::MAX as usize&&terms<=i32::MAX as usize);
        let mut offsets=vec![0i32;rows+1];
        for &(left,right) in destinations{
            assert!(left<rows&&right.is_none_or(|right|right<rows));
            offsets[left+1]+=1;
            if let Some(right)=right{offsets[right+1]+=1;}
        }
        for row in 0..rows{offsets[row+1]=offsets[row+1].checked_add(offsets[row]).expect("incident occurrence count must fit i32");}
        let mut indices=vec![0i32;offsets[rows] as usize];
        let mut cursor=offsets[..rows].to_vec();
        // Match the previous left-then-right indexed-add ordering within each output row.
        for right in [false,true]{
            for (term,&(left,other)) in destinations.iter().enumerate(){
                let destination=if right{other}else{Some(left)};
                if let Some(row)=destination{
                    indices[cursor[row] as usize]=term as i32;cursor[row]+=1;
                }
            }
        }
        let occurrences=indices.len();
        Self{offsets:int(offsets,[rows+1],device),indices:int(indices,[occurrences],device),
            destinations:int(destinations.iter().flat_map(|&(left,right)|
                [left as i32,right.map_or(-1,|right|right as i32)]).collect(),[terms,2],device),
            rows,terms}
    }

    fn index_bytes(&self)->usize{
        (self.rows+1+self.indices.dims()[0]+self.terms*2)*std::mem::size_of::<i32>()
    }

    fn sum(&self, values:Tensor<1>)->Tensor<1>{
        assert_eq!(values.dims(),[self.terms]);
        assert_eq!(values.dtype(),DType::F32,"incident reductions require FP32");
        let device=values.device();
        if self.terms==0{return Tensor::zeros([self.rows],&device);}
        #[cfg(any(test,feature="cpu-oracle"))]
        if values.clone().inner().device()==Device::ndarray(){
            let offsets=self.offsets.to_data().try_to_vec_as::<i32>().expect("CPU incident offsets");
            let gathered=values.select(0,self.indices.clone());
            let ranges=offsets.windows(2).map(|ends|ends[0] as usize..ends[1] as usize).collect::<Vec<_>>();
            return crate::learned_output::DocumentReduction::new(&ranges,&device).sum(gathered);
        }
        Tensor::from_dispatch(<burn::backend::Dispatch as incident_ops::IncidentOps>::incident_sum(
            values.into_dispatch(),self.offsets.clone().into_dispatch(),self.indices.clone().into_dispatch(),
            self.destinations.clone().into_dispatch()))
    }
}

mod incident_ops {
    use burn::backend::{Backend,AutodiffBackend,TensorMetadata,backend_extension,
        autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},
            grads::Gradients,ops::{Backward,Ops,OpsKind}},
        cubecl::dtype_to_storage_type,fusion::custom::TensorSpec,ops::FloatTensorOps,
        tensor::{FloatTensor,IntTensor},wgpu::{CubeBackend,CubeTensor}};
    use burn::cubecl::prelude::*;
    use burn::prelude::Shape;
    use cubecl::frontend::Tensor as View;

    fn sum_meta(_values:&TensorSpec,offsets:&TensorSpec,_indices:&TensorSpec,_destinations:&TensorSpec)->TensorSpec{
        TensorSpec::new(Shape::new([offsets.shape[0]-1]),burn::tensor::DType::F32)
    }
    fn gather_meta(_grad:&TensorSpec,destinations:&TensorSpec)->TensorSpec{
        TensorSpec::new(Shape::new([destinations.shape[0]]),burn::tensor::DType::F32)
    }

    #[backend_extension(Cube,Autodiff,Fusion)]
    pub(super) trait IncidentOps:Backend{
        #[fusion(meta = sum_meta)]
        fn incident_sum(values:FloatTensor<Self>,offsets:IntTensor<Self>,indices:IntTensor<Self>,destinations:IntTensor<Self>)->FloatTensor<Self>;
        #[fusion(meta = gather_meta)]
        fn incident_gather(grad:FloatTensor<Self>,destinations:IntTensor<Self>)->FloatTensor<Self>;
    }

    #[cube(launch)]
    fn sum_kernel<I:Int>(values:&View<f32>,offsets:&View<I>,indices:&View<I>,output:&mut View<f32>,
        #[define(I)] _types:ElemType){
        let row=ABSOLUTE_POS as usize;
        if row>=output.shape(0){terminate!();}
        let mut occurrence=u32::cast_from(offsets[row*offsets.stride(0)]) as usize;
        let end=u32::cast_from(offsets[(row+1)*offsets.stride(0)]) as usize;
        let mut total=0.0f32;
        while occurrence<end{
            let term=u32::cast_from(indices[occurrence*indices.stride(0)]) as usize;
            total+=values[term*values.stride(0)];
            occurrence+=1;
        }
        let destination=row*output.stride(0);
        output[destination]=total;
    }

    #[cube(launch)]
    fn gather_kernel<I:Int>(grad:&View<f32>,destinations:&View<I>,output:&mut View<f32>,
        #[define(I)] _types:ElemType){
        let term=ABSOLUTE_POS as usize;
        if term>=output.shape(0){terminate!();}
        let base=term*destinations.stride(0);
        let left=u32::cast_from(destinations[base]) as usize;
        let right=i32::cast_from(destinations[base+destinations.stride(1)]);
        let mut total=grad[left*grad.stride(0)];
        if right>=0{total+=grad[right as usize*grad.stride(0)];}
        let destination=term*output.stride(0);
        output[destination]=total;
    }

    fn dispatch(client:&Client,rows:usize)->CubeCount{
        let groups=rows.div_ceil(256);
        let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
        let x=groups.min(max_x.min(u16::MAX as u32) as usize);
        let y=groups.div_ceil(x);
        assert!(y<=max_y as usize,"incident reduction exceeds device workgroup limits");
        CubeCount::Static(x as u32,y as u32,1)
    }

    impl IncidentOps for CubeBackend{
        fn incident_sum(values:CubeTensor,offsets:CubeTensor,indices:CubeTensor,_destinations:CubeTensor)->CubeTensor{
            let rows=offsets.shape().dims::<1>()[0]-1;
            let output=Self::float_empty(Shape::new([rows]),&values.device,burn::tensor::DType::F32.into());
            if rows>0{
                let client=values.client.clone();let types=dtype_to_storage_type(offsets.dtype);
                sum_kernel::launch(&client,dispatch(&client,rows),CubeDim::new_1d(256),
                    values.into_tensor_arg(),offsets.into_tensor_arg(),indices.into_tensor_arg(),
                    output.clone().into_tensor_arg(),types);
            }
            output
        }
        fn incident_gather(grad:CubeTensor,destinations:CubeTensor)->CubeTensor{
            let terms=destinations.shape().dims::<2>()[0];
            let output=Self::float_empty(Shape::new([terms]),&grad.device,burn::tensor::DType::F32.into());
            if terms>0{
                let client=grad.client.clone();let types=dtype_to_storage_type(destinations.dtype);
                gather_kernel::launch(&client,dispatch(&client,terms),CubeDim::new_1d(256),
                    grad.into_tensor_arg(),destinations.into_tensor_arg(),output.clone().into_tensor_arg(),types);
            }
            output
        }
    }

    impl<B:Backend+IncidentOps,C:CheckpointStrategy> IncidentOps for Autodiff<B,C>{
        fn incident_sum(values:FloatTensor<Self>,offsets:IntTensor<Self>,indices:IntTensor<Self>,destinations:IntTensor<Self>)->FloatTensor<Self>{
            #[derive(Debug)] struct IncidentBackward;
            impl<B:Backend+IncidentOps> Backward<B,1> for IncidentBackward{
                type State=B::IntTensorPrimitive;
                fn backward(self,ops:Ops<Self::State,1>,grads:&mut Gradients,_checkpointer:&mut Checkpointer){
                    let grad=grads.consume::<B>(&ops.node);
                    if let Some(parent)=ops.parents[0].as_ref(){
                        grads.register::<B>(parent.id,B::incident_gather(grad,ops.state));
                    }
                }
            }
            let node=values.node();
            let output=B::incident_sum(values.into_primitive(),offsets,indices,destinations.clone());
            match IncidentBackward.prepare::<C>([node]).compute_bound().stateful(){
                OpsKind::Tracked(prep)=>prep.finish(destinations,output),
                OpsKind::UnTracked(prep)=>prep.finish(output),
            }
        }
        fn incident_gather(grad:FloatTensor<Self>,destinations:IntTensor<Self>)->FloatTensor<Self>{
            Self::from_inner(B::incident_gather(Self::inner(grad),destinations))
        }
    }
}

#[derive(Config, Debug)]
pub struct EnergyGuidanceConfig {
    pub hidden: usize,
    pub labels: usize,
}

impl EnergyGuidanceConfig {
    pub fn init(&self, device: &Device) -> EnergyGuidance {
        assert!(self.hidden > 0 && self.labels > 1);
        EnergyGuidance {
            local: LinearConfig::new(self.hidden, self.labels).init(device),
            interaction: LinearConfig::new(self.labels, self.labels).with_bias(false).init(device),
            rule_weights: Param::from_tensor(Tensor::zeros([4], device)),
        }
    }
}

/// A small conditional local scorer plus a symmetric bilinear label compatibility term.
#[derive(Module, Debug)]
pub struct EnergyGuidance {
    pub local: Linear,
    pub interaction: Linear,
    /// Learned coefficients for nonmandatory type, antisymmetry, exclusion, cardinality features.
    pub rule_weights: Param<Tensor<1>>,
}

/// Optional host features from the exact tensors/terms used by categorical ranking.
#[derive(Debug,Clone,serde::Serialize)]
pub struct DiscreteEnergyDiagnostics {
    /// Flat [B*M*R] conditional local energies before selecting a label.
    pub local_logits: Vec<f32>,
    /// Candidate-major [B*M]; every incident edge contributes its full FP32 term to each end.
    pub incident_edge_sums: Vec<Vec<f64>>,
    pub rule_weights: Vec<f32>,
}

/// Upload once per plan, reuse for ranking and all guidance steps. Edges are unique, undirected,
/// non-self entity-sharing edges; packed documents and padding never interact.
#[derive(Debug, Clone)]
pub struct EnergyTopology {
    pub documents: Vec<(usize, usize)>,
    real: Tensor<1, Int>,
    local_ranges: DocumentRanges,
    left: Option<Tensor<1, Int>>,
    right: Option<Tensor<1, Int>>,
    edge_ranges: DocumentRanges,
    incident: Option<IncidentReduction>,
    inactive: Option<Tensor<3,Bool>>,
    batch: usize,
    slots: usize,
}

impl EnergyTopology {
    pub fn from_plan(plan:&SlotPlan,device:&Device)->Self{Self::from_plan_edges(plan,device,true)}

    /// Unique undirected entity-sharing edges (host-known; no device readback).
    pub fn edge_count(&self)->usize{self.left.as_ref().map_or(0,|left|left.dims()[0])}

    /// Select finite zeros for inactive slots before projections and reductions.
    pub fn zero_padding(&self, values:Tensor<3>)->Tensor<3>{
        let shape=values.dims();
        assert_eq!([shape[0],shape[1]],[self.batch,self.slots]);
        match &self.inactive {
            Some(inactive)=>values.mask_fill(inactive.clone().expand(shape),0.0),
            None=>values,
        }
    }

    fn from_plan_edges(plan:&SlotPlan,device:&Device,include_edges:bool)->Self{
        let (b, m) = (plan.batch(), plan.slots_per_row());
        debug_assert!(b.checked_mul(m).is_some_and(|slots|slots<=i32::MAX as usize),
            "flat slot indices of a [{b}, {m}] plan must fit i32");
        let mut documents = Vec::new();
        let mut real = Vec::new();
        let mut document = Vec::new();
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut edge_document = Vec::new();
        let mut inactive=(plan.slot_count()!=b*m).then(||vec![true;b*m]);
        for (row, slots) in plan.rows().iter().enumerate() {
            debug_assert!(row<b&&slots.len()<=m,"energy rows must fit the full slot axis");
            for (k, slot) in slots.iter().enumerate() {
                let key = (row, slot.document);
                if documents.last() != Some(&key) { documents.push(key); }
                let d = (documents.len() - 1) as i32;
                let i = row * m + k;
                real.push(i as i32);
                document.push(d);
                if let Some(inactive)=&mut inactive {inactive[i]=false;}
                if include_edges{
                    for &j in plan.neighbors(i){
                        debug_assert!(j<b*m&&j<=i32::MAX as usize,"energy neighbor must be valid before its signed cast");
                        if j>i{left.push(i as i32);right.push(j as i32);edge_document.push(d);}
                    }
                }
            }
        }
        let n = real.len();
        let e = left.len();
        debug_assert!(real.iter().all(|&index|index>=0&&(index as usize)<b*m),"energy local selectors must index the full slot axis");
        debug_assert!(left.iter().chain(&right).all(|&index|index>=0&&(index as usize)<b*m
            &&plan.slot(index as usize/m,index as usize%m).is_some()),"energy edge selectors must index real full-axis slots");
        debug_assert_eq!(left.len(),right.len());
        let local_ranges = document_ranges(document.into_iter(), documents.len());
        let edge_ranges = document_ranges(edge_document.into_iter(), documents.len());
        let incident=(e>0).then(||IncidentReduction::new(b*m,&left.iter().zip(&right)
            .map(|(&left,&right)|(left as usize,Some(right as usize))).collect::<Vec<_>>(),device));
        Self {
            documents, real: int(real, [n], device), local_ranges, edge_ranges, incident,
            left: (e > 0).then(|| int(left, [e], device)),
            right: (e > 0).then(|| int(right, [e], device)),
            inactive:inactive.map(|values|boolean(values,[b,m,1],device)), batch:b, slots:m,
        }
    }

    /// Rebuild entity-sharing edges from actual decoded pairs. Missing pairs have no neighbors;
    /// a subject/object identity within one fact does not invalidate that fact.
    pub fn from_resolved_pairs(plan: &SlotPlan, pairs: &[Option<(usize,usize)>], device: &Device) -> Self {
        let mut result=Self::from_plan_edges(plan,device,false);
        assert_eq!(pairs.len(),plan.batch()*plan.slots_per_row());
        let mut left=Vec::new();let mut right=Vec::new();let mut documents=Vec::new();
        for (d,&(row,document)) in result.documents.iter().enumerate(){
            let mut incident=std::collections::BTreeMap::<usize,Vec<usize>>::new();
            for (query,_) in plan.rows()[row].iter().enumerate().filter(|(_,slot)|slot.document==document){
                let flat=row*plan.slots_per_row()+query;
                if let Some((subject,object))=pairs[flat]{
                    incident.entry(subject).or_default().push(flat);
                    if object!=subject{incident.entry(object).or_default().push(flat);}
                }
            }
            // Merge each query's two already ordered incident lists. Emitting by left
            // query then right query preserves the original BTreeSet edge order.
            for (query,_) in plan.rows()[row].iter().enumerate().filter(|(_,slot)|slot.document==document){
                let a=row*plan.slots_per_row()+query;
                let Some((subject,object))=pairs[a] else {continue;};
                let subject=&incident[&subject];
                let object=&incident[&object];
                let (mut first,mut second)=(subject.partition_point(|&b|b<=a),object.partition_point(|&b|b<=a));
                while first<subject.len()||second<object.len(){
                    let b=match (subject.get(first),object.get(second)){
                        (Some(&left),Some(&right))=>left.min(right),
                        (Some(&left),None)=>left,
                        (None,Some(&right))=>right,
                        (None,None)=>unreachable!(),
                    };
                    if subject.get(first)==Some(&b){first+=1;}
                    if object.get(second)==Some(&b){second+=1;}
                    debug_assert!(a<pairs.len()&&b<pairs.len()&&a<=i32::MAX as usize&&b<=i32::MAX as usize,
                        "resolved energy edges must be valid before their signed casts");
                    left.push(a as i32);right.push(b as i32);documents.push(d as i32);
                }
            }
        }
        debug_assert!(left.iter().chain(&right).all(|&index|index>=0&&(index as usize)<pairs.len()
            &&plan.slot(index as usize/plan.slots_per_row(),index as usize%plan.slots_per_row()).is_some()),
            "resolved energy edges must index the original full slot axis");
        debug_assert_eq!(left.len(),right.len());
        let n=left.len();
        result.edge_ranges = document_ranges(documents.into_iter(), result.documents.len());
        result.incident=(n>0).then(||IncidentReduction::new(result.batch*result.slots,&left.iter().zip(&right)
            .map(|(&left,&right)|(left as usize,Some(right as usize))).collect::<Vec<_>>(),device));
        result.left=(n>0).then(||int(left,[n],device));
        result.right=(n>0).then(||int(right,[n],device));
        result
    }
}

/// Topology construction emits terms grouped by document. Keep the ranges on the host: no readback.
fn document_ranges(documents: impl Iterator<Item = i32>, count: usize) -> DocumentRanges {
    let mut documents = documents.peekable();
    let mut cursor = 0;
    debug_assert!(count<=i32::MAX as usize,"document range IDs must fit i32");
    let ranges=(0..count).map(|document| {
        let start = cursor;
        while documents.peek() == Some(&(document as i32)) { documents.next(); cursor += 1; }
        start..cursor
    }).collect();
    debug_assert!(documents.next().is_none(),"document terms must have ordered in-range document IDs");
    DocumentRanges {ranges,reduction:std::sync::Arc::new(std::sync::OnceLock::new())}
}

/// Host ranges serve final FP64 ranking unchanged; differentiable calls share uploaded indices.
#[derive(Debug,Clone)]
struct DocumentRanges {
    ranges:Vec<std::ops::Range<usize>>,
    reduction:std::sync::Arc<std::sync::OnceLock<crate::learned_output::DocumentReduction>>,
}
impl std::ops::Deref for DocumentRanges {
    type Target=[std::ops::Range<usize>];
    fn deref(&self)->&Self::Target {&self.ranges}
}
fn sum_documents(terms: Tensor<1>, ranges: &DocumentRanges) -> Tensor<1> {
    ranges.reduction.get_or_init(||crate::learned_output::DocumentReduction::new(ranges,&terms.device())).sum(terms)
}

/// Final categorical ranking deliberately has a different reduction boundary from training:
/// retain FP32 model terms, but accumulate them in document/term order on the host in FP64.
/// Expanded categorical factors first count their active terms by feature, just like the
/// grouped shortcut, so neither GPU atomic ordering nor FP32 weighted-count rounding decides MAP.
fn final_document_energies(local: &[f32], local_ranges: &[std::ops::Range<usize>],
    edges: &[f32], edge_ranges: &[std::ops::Range<usize>],
    counts: &[[u64;4]], weights: &[f32]) -> Vec<f64> {
    assert_eq!(local_ranges.len(), edge_ranges.len());
    assert_eq!(counts.len(), local_ranges.len());
    assert_eq!(weights.len(), 4);
    local_ranges.iter().zip(edge_ranges).zip(counts).map(|((local_range, edge_range), counts)| {
        let mut energy = 0.0f64;
        for &term in &local[local_range.clone()] { energy += f64::from(term); }
        for &term in &edges[edge_range.clone()] { energy += f64::from(term); }
        for feature in 0..4 { energy += counts[feature] as f64 * f64::from(weights[feature]); }
        energy
    }).collect()
}

/// Candidate-major host energies; equal energies always retain the lowest candidate index.
pub fn select_energy_candidates(scores: &[Vec<f64>]) -> Vec<usize> {
    assert!((2..=8).contains(&scores.len()), "reranking requires 2–8 graphs");
    let documents = scores[0].len();
    assert!(scores.iter().all(|candidate| candidate.len() == documents));
    (0..documents).map(|document| (0..scores.len()).min_by(|&a, &b|
        scores[a][document].total_cmp(&scores[b][document]).then(a.cmp(&b))).unwrap()).collect()
}

#[cfg(test)]
mod final_ranking_tests {
    use super::*;
    use rayon::prelude::*;

    fn energy(local: &[f32], counts: [u64;4], weights: [f32;4]) -> Vec<f64> {
        final_document_energies(local,&[0..local.len()],&[],&[0..0],&[counts],&weights)
    }

    #[test]
    fn final_ranking_cancellation_uses_ordered_f64_terms() {
        let big = 16_777_216.0f32;
        assert_eq!((big+1.0)-big,0.0);
        assert_eq!((big-big)+1.0,1.0);
        let scores = vec![energy(&[big,1.0,-big],[0;4],[0.0;4]),energy(&[0.5],[0;4],[0.0;4])];
        assert_eq!(scores,vec![vec![1.0],vec![0.5]]);
        assert_eq!(select_energy_candidates(&scores),vec![1]);
    }

    #[test]
    fn final_ranking_seven_factors_do_not_create_fp32_count_ties() {
        let weight = 0.1f32;
        let expanded_fp32 = (0..7).fold(0.0f32,|sum,_|sum+weight);
        assert_ne!(expanded_fp32,7.0*weight);
        let mut expanded_counts = [0;4];
        for _ in 0..7 { expanded_counts[0] += 1; }
        let grouped = energy(&[],[7,0,0,0],[weight,0.0,0.0,0.0]);
        let expanded = energy(&[],expanded_counts,[weight,0.0,0.0,0.0]);
        assert_eq!(grouped,expanded);
        assert_eq!(grouped,vec![7.0*f64::from(weight)]);
        assert_eq!(select_energy_candidates(&[grouped,energy(&[0.7],[0;4],[0.0;4])]),vec![1]);
    }

    #[test]
    fn final_ranking_preserves_empty_documents_and_index_ties() {
        let scores = final_document_energies(&[2.0],&[0..0,0..1,1..1],
            &[-1.0],&[0..0,0..1,1..1],&[[0;4];3],&[0.0;4]);
        assert_eq!(scores,vec![0.0,1.0,0.0]);
        for candidates in 2..=8 {
            assert_eq!(select_energy_candidates(&vec![scores.clone();candidates]),vec![0;3]);
        }
    }

    #[test]
    fn final_ranking_selection_is_identical_across_thread_counts() {
        let run = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
            (0..128).into_par_iter().map(|document| {
                let scores = vec![
                    energy(&[16_777_216.0,1.0,-16_777_216.0],[0;4],[0.0;4]),
                    energy(&[0.5],[0;4],[0.0;4]),
                    energy(&[],[7,0,0,0],[0.1,0.0,0.0,0.0]),
                ];
                (document,select_energy_candidates(&scores))
            }).collect::<Vec<_>>()
        });
        let serial = run(1);
        let parallel = run(4);
        assert_eq!(serial,parallel);
        assert!(serial.iter().all(|(_,selected)| selected == &[1]));
    }

    #[test]
    fn observed_energy_capture_preserves_ordinary_ranking_bits_cpu() {
        use crate::{Candidates,DocumentEntities,Entity,TokenSpan};
        let device=Device::ndarray();
        let document=DocumentEntities {entities:(0..3).map(|i|Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::one_document_per_row(&[3],3),
            &[vec![document]],&Candidates::AllOrderedPairs).unwrap();
        let topology=EnergyTopology::from_plan(&plan,&device);
        let model=EnergyGuidanceConfig::new(2,3).init(&device);
        let context=Tensor::from_data(TensorData::new((0..12).map(|i|i as f32/10.0).collect::<Vec<_>>(),[1,6,2]),&device);
        let first=vec![0,1,2,0,1,2];let second=vec![2,1,0,2,1,0];let candidates=[first.as_slice(),second.as_slice()];
        let counts=vec![vec![[0;4]],vec![[0;4]]];
        let ordinary=model.discrete_energies(context.clone(),&candidates,&topology,&counts);
        let (off,absent)=model.discrete_energies_observed(context.clone(),&candidates,&topology,&counts,false);
        let (on,present)=model.discrete_energies_observed(context,&candidates,&topology,&counts,true);
        let bits=|values:&Vec<Vec<f64>>|values.iter().flatten().map(|v|v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&ordinary),bits(&off));assert_eq!(bits(&ordinary),bits(&on));assert!(absent.is_none());
        assert_eq!(select_energy_candidates(&ordinary),select_energy_candidates(&on));
        let features=present.unwrap();assert_eq!(features.local_logits.len(),18);
        for (k,labels) in candidates.iter().enumerate() {
            let local:f64=labels.iter().enumerate().map(|(slot,&label)|f64::from(features.local_logits[slot*3+label])).sum();
            let edges:f64=features.incident_edge_sums[k].iter().sum::<f64>()*0.5;
            assert!((local+edges-on[k][0]).abs()<1e-8);
        }
    }
}

#[cfg(test)]
mod dirty_padding_tests {
    use super::*;
    use crate::{Candidates,DocumentEntities,Entity,TokenSpan};

    #[test]
    fn exp004_energy_dirty_padding_preserves_real_outputs_and_actual_gradients_cpu(){
        let device=Device::ndarray().autodiff();device.seed(5298);
        let document=DocumentEntities{entities:(0..2).map(|index|Entity::provided(vec![TokenSpan::new(index,index+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::one_document_per_row(&[2],2),&[vec![document]],&Candidates::AllOrderedPairs).unwrap().with_slot_padding(4);
        let topology=EnergyTopology::from_plan(&plan,&device);
        let model=EnergyGuidanceConfig::new(2,3).init(&device);
        let run=|dirty:bool|{
            let pad=if dirty{f32::NAN}else{0.0};
            let context=Tensor::<3>::from_data(TensorData::new(vec![0.2f32,-0.3,0.4,0.1,pad,pad,pad,pad],[1,4,2]),&device).require_grad();
            let z=Tensor::<3>::from_data(TensorData::new(vec![0.2f32,0.3,0.5,0.1,0.7,0.2,pad,pad,pad,pad,pad,pad],[1,4,3]),&device).require_grad();
            let energy=model.forward(context.clone(),z.clone(),&topology);
            let analytic=model.gradient(context.clone(),z.clone(),&topology);
            let data=|value:Tensor<3>|value.to_data().try_to_vec_as::<f32>().unwrap();
            let energy_values=energy.to_data().try_to_vec_as::<f32>().unwrap();
            let analytic_values=data(analytic.clone());
            assert!(energy_values.iter().chain(&analytic_values).all(|value|value.is_finite()));
            assert!(analytic_values[6..].iter().all(|&value|value==0.0));
            let gradients=(energy.sum()+analytic.sum()).backward();
            let context_grad=data(context.grad(&gradients).unwrap());
            let z_grad=data(z.grad(&gradients).unwrap());
            assert!(context_grad[4..].iter().chain(&z_grad[6..]).all(|&value|value==0.0));
            let mut observed=vec![energy_values,analytic_values,context_grad,z_grad];
            for parameter in [model.local.weight.val(),model.interaction.weight.val()]{
                observed.push(parameter.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap());
            }
            observed.push(model.local.bias.as_ref().unwrap().val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap());
            assert!(observed.iter().flatten().all(|value|value.is_finite()));
            observed
        };
        assert_eq!(run(false),run(true),"dirty inactive slots must not alter any real value or actual gradient");
    }

    #[test]
    fn exp004_energy_unknown_nonfinite_scores_are_selected_out_before_softplus_cpu(){
        let device=Device::ndarray().autodiff();
        let gold=Tensor::<1>::from_data(TensorData::new(vec![0.4f32,f32::NAN,f32::INFINITY],[3]),&device).require_grad();
        let negative=Tensor::<1>::from_data(TensorData::new(vec![0.1f32,f32::NEG_INFINITY,f32::NAN],[3]),&device).require_grad();
        let eligible=Tensor::from_data(TensorData::new(vec![1.0f32,0.0,0.0],[3]),&device);
        let loss=energy_rank_loss(gold.clone(),negative.clone(),eligible,1.0);
        let actual=loss.to_data().try_to_vec_as::<f32>().unwrap()[0];
        assert!((actual-(1.3f32.exp()+1.0).ln()).abs()<1e-6);
        let gradients=loss.backward();
        for input in [gold,negative]{
            let values=input.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
            assert!(values.iter().all(|value|value.is_finite()));
            assert_eq!(&values[1..],&[0.0,0.0]);
        }
    }
}

#[cfg(test)]
mod document_reduction_tests {
    use super::*;

    #[test]
    fn segmented_energy_sums_and_adjoints_match_f64() {
        let device = Device::ndarray().autodiff();
        let values: Vec<f32> = (0..4099).map(|i| ((i * 17 % 101) as f32 - 50.0) / 64.0).collect();
        let terms = Tensor::<1>::from_data(TensorData::new(values.clone(), [values.len()]), &device).require_grad();
        let ranges = vec![0..3, 3..3, 3..2052, 2052..4099];
        let documents=DocumentRanges {ranges:ranges.clone(),reduction:std::sync::Arc::new(std::sync::OnceLock::new())};
        let before=burn::backend::autodiff::profile::registration_counts();
        let sums = sum_documents(terms.clone(), &documents);
        let after=burn::backend::autodiff::profile::registration_counts();
        let reference=Tensor::cat(ranges.iter().map(|range|if range.is_empty() {Tensor::zeros([1],&device)}
            else {terms.clone().slice([range.clone()]).sum()}).collect(),0);
        let end=burn::backend::autodiff::profile::registration_counts();
        assert_eq!(sums.to_data(),reference.to_data());
        eprintln!("energy_document registration_counts old=({}, {}) new=({}, {})",
            end.0-after.0,end.1-after.1,after.0-before.0,after.1-before.1);
        if end.0>after.0 {assert!(after.0-before.0<end.0-after.0);}
        let actual = sums.clone().inner().into_data().try_to_vec::<f32>().unwrap();
        for (value, range) in actual.iter().zip(&ranges) {
            let expected: f64 = values[range.clone()].iter().map(|&v| f64::from(v)).sum();
            assert!((f64::from(*value) - expected).abs() <= 1e-5 + 1e-4 * expected.abs());
        }
        let weights = Tensor::<1>::from_floats([1.0,2.0,3.0,4.0], &device);
        let gradients = (sums * weights).sum().backward();
        let gradient = terms.grad(&gradients).unwrap().into_data().try_to_vec::<f32>().unwrap();
        for (document, range) in ranges.iter().enumerate() {
            assert!(gradient[range.clone()].iter().all(|&v| v == (document+1) as f32));
        }
        assert_eq!(&*document_ranges([0,0,2,2,3].into_iter(), 5), &[0..2,2..2,2..4,4..5,5..5]);
    }
}

#[cfg(test)]
mod dense_rank_tests {
    use super::*;
    use crate::{Candidates,DocumentEntities,Entity,TokenSpan};

    /// Preserve the previous per-edge projection as an independent algebra/adjoint reference.
    fn old_dense_energy(model:&EnergyGuidance,local:Tensor<3>,z:Tensor<3>,
        topology:&EnergyTopology,factors:&SoftConstraintFactors)->Tensor<1>{
        let [b,m,r]=z.dims();
        let flat=topology.zero_padding(z.clone().cast(DType::F32)).reshape([b*m,r]);
        let local=topology.zero_padding(local.cast(DType::F32)).reshape([b*m,r]);
        let terms=(local*flat.clone()).sum_dim(1).reshape([b*m]).select(0,topology.real.clone());
        let mut energy=sum_documents(terms,&topology.local_ranges);
        if let (Some(left),Some(right))=(&topology.left,&topology.right){
            let terms=(flat.clone().select(0,left.clone()).matmul(model.compatibility())
                *flat.select(0,right.clone())).sum_dim(1).squeeze_dim::<1>(1);
            energy=energy+sum_documents(terms,&topology.edge_ranges);
        }
        energy+factors.energy(z,model.rule_weights.val())
    }

    #[test]
    fn soft_rank_slot_projection_matches_old_dense_values_and_gradients_cpu(){
        fn host<const D:usize>(tensor:Tensor<D>)->Vec<f32>{
            tensor.to_data().try_to_vec_as::<f32>().unwrap()
        }
        let device=Device::ndarray().autodiff();
        let entities=|n|DocumentEntities{entities:(0..n).map(|i|
            Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::packed(vec![vec![4,2],vec![2],vec![]],6),
            &[vec![entities(4),entities(2)],vec![entities(2)],vec![]],&Candidates::AllOrderedPairs)
            .unwrap().with_slot_padding(16);
        let topology=EnergyTopology::from_plan(&plan,&device);
        let (b,m,r)=(plan.batch(),plan.slots_per_row(),5);
        assert!(topology.edge_count()>b*m,"fixture must reuse projections across edges");
        let mut context=vec![f32::NAN;b*m*2];
        let mut gold=vec![f32::NAN;b*m*r];
        for (row,slots) in plan.rows().iter().enumerate(){for query in 0..slots.len(){
            let flat=row*m+query;
            for channel in 0..2{context[flat*2+channel]=((flat*7+channel*3)%29) as f32/37.0-0.4;}
            let values=(0..r).map(|label|(1+(flat*3+label*5)%11) as f32).collect::<Vec<_>>();
            let total=values.iter().sum::<f32>();
            for label in 0..r{gold[flat*r+label]=values[label]/total;}
        }}
        let mut negative=gold.clone();
        let mut terms=Vec::new();
        for (document,&(row,doc)) in topology.documents.iter().enumerate(){
            let flats=plan.rows()[row].iter().enumerate().filter_map(|(query,slot)|
                (slot.document==doc).then_some(row*m+query)).collect::<Vec<_>>();
            let first=flats[0];let last=*flats.last().unwrap();
            // A uniform native label set coexists with posterior-filled soft labels.
            gold[first*r..(first+1)*r].copy_from_slice(&[0.0,0.5,0.5,0.0,0.0]);
            negative[first*r..(first+1)*r].copy_from_slice(&[0.0,0.0,0.0,1.0,0.0]);
            terms.extend([
                SoftFactor{document,left:first*r+1,right:None,feature:0},
                SoftFactor{document,left:first*r+2,right:Some(last*r+3),feature:1},
                SoftFactor{document,left:first*r+1,right:Some(first*r+1),feature:2},
                SoftFactor{document,left:first*r+2,right:Some(last*r+4),feature:3},
            ]);
        }
        let factors=SoftConstraintFactors::new(&terms,topology.documents.len(),b*m*r,&device);
        let mut model=EnergyGuidanceConfig::new(2,r).init(&device);
        model.local.weight=Param::from_tensor(Tensor::from_data(TensorData::new(
            (0..2*r).map(|i|(i as f32-4.0)/17.0).collect::<Vec<_>>(),[2,r]),&device));
        model.local.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(
            (0..r).map(|i|(i as f32-2.0)/23.0).collect::<Vec<_>>(),[r]),&device)));
        model.interaction.weight=Param::from_tensor(Tensor::from_data(TensorData::new(
            (0..r*r).map(|i|((i*7%19) as f32-9.0)/29.0).collect::<Vec<_>>(),[r,r]),&device));
        model.rule_weights=Param::from_tensor(Tensor::from_floats([0.17,-0.23,0.31,0.11],&device));
        let run=|old:bool|{
            let context=Tensor::<3>::from_data(TensorData::new(context.clone(),[b,m,2]),&device).require_grad();
            let gold=Tensor::<3>::from_data(TensorData::new(gold.clone(),[b,m,r]),&device).require_grad();
            let negative=Tensor::<3>::from_data(TensorData::new(negative.clone(),[b,m,r]),&device).require_grad();
            let local=model.local.forward(topology.zero_padding(context.clone()));
            let energy=|z|if old{old_dense_energy(&model,local.clone(),z,&topology,&factors)}
                else{model.forward_projected_with_factors(local.clone(),z,&topology,&factors)};
            let good=energy(gold.clone());let bad=energy(negative.clone());
            let losses=softplus(good.clone()-bad.clone()+0.3,1.0);
            let loss=(losses.clone()*Tensor::from_floats([0.5,1.0/3.0,0.2],&device)).mean();
            let mut observed=vec![host(good),host(bad),host(losses),host(loss.clone())];
            let gradients=loss.backward();
            let context_grad=host(context.grad(&gradients).unwrap());
            let gold_grad=host(gold.grad(&gradients).unwrap());
            let negative_grad=host(negative.grad(&gradients).unwrap());
            for (row,slots) in plan.rows().iter().enumerate(){for query in slots.len()..m{
                let flat=row*m+query;
                assert!(context_grad[flat*2..(flat+1)*2].iter().all(|&v|v==0.0));
                assert!(gold_grad[flat*r..(flat+1)*r].iter().chain(
                    &negative_grad[flat*r..(flat+1)*r]).all(|&v|v==0.0));
            }}
            observed.extend([context_grad,gold_grad,negative_grad]);
            for parameter in [model.local.weight.val(),model.interaction.weight.val()]{
                observed.push(host(parameter.grad(&gradients).unwrap()));
            }
            for parameter in [model.local.bias.as_ref().unwrap().val(),model.rule_weights.val()]{
                observed.push(host(parameter.grad(&gradients).unwrap()));
            }
            assert!(observed.iter().flatten().all(|v|v.is_finite()));
            assert!(observed[4..].iter().all(|gradient|gradient.iter().any(|&v|v!=0.0)));
            observed
        };
        let reference=run(true);let actual=run(false);
        for (group,(actual,reference)) in actual.iter().zip(&reference).enumerate(){
            assert_eq!(actual.len(),reference.len());
            for (index,(&actual,&reference)) in actual.iter().zip(reference).enumerate(){
                // Per-slot matmul and its gathered adjoint may reassociate FP32 reductions.
                let tolerance=1e-6+1e-5*reference.abs();
                assert!((actual-reference).abs()<=tolerance,
                    "group {group}, index {index}: actual={actual}, reference={reference}, tolerance={tolerance}");
            }
        }
    }
}

impl EnergyGuidance {
    fn compatibility(&self) -> Tensor<2> {
        let w = self.interaction.weight.val().cast(DType::F32);
        (w.clone() + w.transpose()).mul_scalar(0.5)
    }

    /// Real per-query signals for learned output heads. Interaction and rule terms are incident
    /// contributions, not a partition of the document total; no categorical score is fabricated.
    pub fn output_features(&self,context:Tensor<3>,z:Tensor<3>,topology:&EnergyTopology,
        factors:&SoftConstraintFactors)->(Tensor<3>,Tensor<3>){
        let [b,m,r]=z.dims();let device=z.device();
        assert_eq!([b,m],[topology.batch,topology.slots]);
        let local=topology.zero_padding(self.local.forward(topology.zero_padding(context.cast(DType::F32))));
        let z=topology.zero_padding(z.cast(DType::F32));
        let flat=z.clone().reshape([b*m,r]);
        let incident=if let (Some(left),Some(right))=(&topology.left,&topology.right){
            // Compatibility has no bias: project each query once, not each repeated endpoint.
            let projected=flat.clone().matmul(self.compatibility());
            let edge=(projected.select(0,left.clone())
                *flat.select(0,right.clone())).sum_dim(1).reshape([left.dims()[0]]);
            topology.incident.as_ref().expect("edge incident reduction").sum(edge)
        }else{Tensor::zeros([b*m],&device)};
        let rules=factors.incident_terms(z,self.rule_weights.val().cast(DType::F32));
        (local,Tensor::cat(vec![incident.reshape([b,m,1]),rules],2))
    }

    /// Explicit categorical counterpart of `output_features`. Label choices are constants, but
    /// selected compatibility entries and all local/rule parameters retain their gradients.
    /// Edge intermediates have one value per edge, never one row per edge and label class.
    pub fn output_features_categorical(&self,context:Tensor<3>,labels:Tensor<2,Int>,
        topology:&EnergyTopology,factors:&SoftConstraintFactors)->(Tensor<3>,Tensor<3>){
        let local=self.local.forward(topology.zero_padding(context.cast(DType::F32)));
        self.output_features_categorical_from_local(local,labels,topology,factors)
    }

    /// Reuse an attached local projection across rounds with the same immutable pair context.
    /// Label choices and incident compatibility/rule contributions remain specific to each round.
    pub fn output_features_categorical_from_local(&self,local:Tensor<3>,labels:Tensor<2,Int>,
        topology:&EnergyTopology,factors:&SoftConstraintFactors)->(Tensor<3>,Tensor<3>){
        let [b,m]=labels.dims();let device=labels.device();
        assert_eq!([b,m],[topology.batch,topology.slots]);
        assert_eq!(local.dims()[..2],[b,m]);
        let local=topology.zero_padding(local.cast(DType::F32));
        let r=local.dims()[2];
        let incident=if let Some(edge)=self.categorical_edge_terms(labels.clone(),r,topology){
            topology.incident.as_ref().expect("categorical incident reduction").sum(edge)
        }else{Tensor::zeros([b*m],&device)};
        let rules=factors.incident_terms_categorical(labels,r,self.rule_weights.val().cast(DType::F32));
        (local,Tensor::cat(vec![incident.reshape([b,m,1]),rules],2))
    }

    fn categorical_edge_terms(&self,labels:Tensor<2,Int>,classes:usize,
        topology:&EnergyTopology)->Option<Tensor<1>>{
        let (Some(left),Some(right))=(&topology.left,&topology.right)else{return None;};
        let labels=labels.reshape([topology.batch*topology.slots]);
        let indices=labels.clone().select(0,left.clone()).mul_scalar(classes as i32)
            +labels.select(0,right.clone());
        Some(self.compatibility().reshape([classes*classes]).select(0,indices))
    }

    /// One energy per nonempty candidate document, in `topology.documents` order. These are sums,
    /// not means: every real local term and every unique graph edge contributes exactly once.
    pub fn forward(&self, context: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology) -> Tensor<1> {
        self.forward_projected(self.local.forward(topology.zero_padding(context.cast(DType::F32))), z, topology)
    }

    /// Reuse one attached physical-mode local projection across gold/corrupted graphs and the
    /// detached learned-output features. This method performs no neural local forward. Soft labels
    /// are projected once per slot before gathering edges. The matmul and backward reductions
    /// may reassociate FP32 sums; label distributions and document sums are unchanged.
    pub fn forward_projected(&self, local: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology) -> Tensor<1> {
        let [b, m, r] = z.dims();
        assert_eq!([b, m], [topology.batch, topology.slots]);
        let z = topology.zero_padding(z.cast(DType::F32)).reshape([b * m, r]);
        assert_eq!(local.dims(), [b, m, r]);
        let local = topology.zero_padding(local.cast(DType::F32)).reshape([b * m, r]);
        let terms = (local * z.clone()).sum_dim(1).reshape([b * m]).select(0, topology.real.clone());
        let mut result = sum_documents(terms, &topology.local_ranges);
        if let (Some(left), Some(right)) = (&topology.left, &topology.right) {
            let projected = z.clone().matmul(self.compatibility());
            let terms = (projected.select(0, left.clone())
                * z.select(0, right.clone())).sum_dim(1).squeeze_dim::<1>(1);
            result = result + sum_documents(terms, &topology.edge_ranges);
        }
        result
    }

    /// Exact analytic derivative of the factorized energy w.r.t. the unconstrained soft labels.
    /// No gradient through an argmax, no nested backward, and no document-sized dense adjacency.
    pub fn gradient(&self, context: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology) -> Tensor<3> {
        let [b, m, r] = z.dims();
        assert_eq!([b, m], [topology.batch, topology.slots]);
        let z = topology.zero_padding(z.cast(DType::F32)).reshape([b * m, r]);
        let mut gradient = self.local.forward(topology.zero_padding(context.cast(DType::F32))).reshape([b * m, r]);
        if let (Some(left), Some(right)) = (&topology.left, &topology.right) {
            let w = self.compatibility();
            gradient = gradient.select_assign(0, left.clone(), z.clone().select(0, right.clone()).matmul(w.clone()), IndexingUpdateOp::Add);
            gradient = gradient.select_assign(0, right.clone(), z.select(0, left.clone()).matmul(w), IndexingUpdateOp::Add);
        }
        topology.zero_padding(gradient.reshape([b, m, r]))
    }

    /// Proposed approximate correction, disabled by the caller by default. Feed the returned
    /// posterior into the usual partial-progress blend, not a second softmax.
    pub fn correct_logits(&self, context: Tensor<3>, z: Tensor<3>, logits: Tensor<3>, topology: &EnergyTopology, lambda: f64) -> Tensor<3> {
        assert!(lambda.is_finite() && lambda >= 0.0);
        softmax(logits.cast(DType::F32) - self.gradient(context, z, topology).mul_scalar(lambda), 2)
    }

    /// Lowest-energy finished candidate independently for each packed document. Soft labels
    /// retain their local/bilinear polynomial; they are never replaced by argmax labels.
    /// Optional expanded factors require categorical inputs and count active terms before
    /// weighting, using the same ordered host FP64 final reduction as selected gathers.
    pub fn rerank(&self, context: Tensor<3>, candidates: &[Tensor<3>], topology: &EnergyTopology,
        factors: Option<&SoftConstraintFactors>) -> Vec<usize> {
        assert!((2..=8).contains(&candidates.len()), "reranking requires 2–8 graphs");
        let [b,m,_] = context.dims();
        let r = self.interaction.weight.val().dims()[0];
        let local = self.local.forward(topology.zero_padding(context.cast(DType::F32))).reshape([b*m,r]);
        let compatibility = self.compatibility();
        let weights = self.rule_weights.val().to_data().try_to_vec_as::<f32>().expect("FP32 rule weights");
        let scores: Vec<_> = candidates.iter().map(|z| {
            let counts = factors.map_or_else(||vec![[0;4];topology.documents.len()], |f| f.categorical_counts(z.clone()));
            let z = z.clone().cast(DType::F32).reshape([b*m,r]);
            let terms = (local.clone()*z.clone()).sum_dim(1).reshape([b*m]).select(0,topology.real.clone())
                .to_data().try_to_vec_as::<f32>().expect("FP32 local energy terms");
            let edges = match (&topology.left,&topology.right) {
                (Some(left),Some(right)) => (z.clone().select(0,left.clone()).matmul(compatibility.clone())
                    * z.select(0,right.clone())).sum_dim(1).reshape([left.dims()[0]])
                    .to_data().try_to_vec_as::<f32>().expect("FP32 pair energy terms"),
                _ => Vec::new(),
            };
            final_document_energies(&terms,&topology.local_ranges,&edges,&topology.edge_ranges,&counts,&weights)
        }).collect();
        select_energy_candidates(&scores)
    }

    pub fn forward_with_factors(&self, context: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology, factors: &SoftConstraintFactors) -> Tensor<1> {
        self.forward(context, z.clone(), topology) + factors.energy(z, self.rule_weights.val())
    }

    pub fn forward_projected_with_factors(&self, local: Tensor<3>, z: Tensor<3>,
        topology: &EnergyTopology, factors: &SoftConstraintFactors) -> Tensor<1> {
        self.forward_projected(local, z.clone(), topology) + factors.energy(z, self.rule_weights.val())
    }

    /// Differentiable energy for known categorical choices, reusing the attached local scores.
    /// Callers with distributions or label sets must use `forward_projected_with_factors`.
    pub fn forward_projected_categorical_with_factors(&self,local:Tensor<3>,labels:Tensor<2,Int>,
        topology:&EnergyTopology,factors:&SoftConstraintFactors)->Tensor<1>{
        let [b,m,r]=local.dims();
        assert_eq!([b,m],[topology.batch,topology.slots]);
        assert_eq!(labels.dims(),[b,m]);
        let local=topology.zero_padding(local.cast(DType::F32)).reshape([b*m,r]);
        let terms=local.gather(1,labels.clone().reshape([b*m,1])).reshape([b*m])
            .select(0,topology.real.clone());
        let mut result=sum_documents(terms,&topology.local_ranges);
        if let Some(terms)=self.categorical_edge_terms(labels.clone(),r,topology){
            result=result+sum_documents(terms,&topology.edge_ranges);
        }
        result+factors.energy_categorical(labels,r,self.rule_weights.val())
    }

    /// Finished categorical graphs gather their selected FP32 local/pair terms. Only final
    /// ranking reads these terms back for fixed-order FP64 accumulation; differentiable
    /// training and step guidance retain their parallel GPU reductions.
    pub fn discrete_energies(&self, context: Tensor<3>, candidates: &[&[usize]],
        topology: &EnergyTopology, feature_counts: &[Vec<[u64;4]>]) -> Vec<Vec<f64>> {
        self.discrete_energies_observed(context,candidates,topology,feature_counts,false).0
    }

    /// Diagnostics never alter ranking inputs, term order, or the ordinary FP64 reduction.
    pub fn discrete_energies_observed(&self, context:Tensor<3>, candidates:&[&[usize]],
        topology:&EnergyTopology, feature_counts:&[Vec<[u64;4]>], capture:bool)
        ->(Vec<Vec<f64>>,Option<DiscreteEnergyDiagnostics>) {
        let local = self.local.forward(topology.zero_padding(context.cast(DType::F32)));
        self.discrete_energies_projected_observed(local,candidates,topology,feature_counts,capture)
    }

    /// Rank final grouped graphs using the same cached local projection as FactOutputDecider.
    /// Only topology/factor counts change after grouping; no identical local neural forward repeats.
    pub fn discrete_energies_projected(&self, local: &Tensor<3>, candidates: &[&[usize]],
        topology: &EnergyTopology, feature_counts: &[Vec<[u64;4]>]) -> Vec<Vec<f64>> {
        self.discrete_energies_projected_observed(local.clone(),candidates,topology,feature_counts,false).0
    }

    fn discrete_energies_projected_observed(&self, local: Tensor<3>, candidates: &[&[usize]],
        topology: &EnergyTopology, feature_counts: &[Vec<[u64;4]>], capture: bool)
        -> (Vec<Vec<f64>>, Option<DiscreteEnergyDiagnostics>) {
        let [b,m,r] = local.dims();
        assert_eq!([b,m], [topology.batch,topology.slots]);
        assert_eq!(r, self.interaction.weight.val().dims()[0]);
        let device = local.device();
        let local = local.cast(DType::F32).reshape([b*m*r]);
        let compatibility = self.compatibility().reshape([r*r]);
        let weights = self.rule_weights.val().to_data().try_to_vec_as::<f32>().expect("FP32 rule weights");
        assert_eq!(candidates.len(),feature_counts.len());
        let mut diagnostics=capture.then(||DiscreteEnergyDiagnostics {
            local_logits:local.clone().to_data().try_to_vec_as::<f32>().expect("FP32 local energy features"),
            incident_edge_sums:Vec::with_capacity(candidates.len()),rule_weights:weights.clone(),
        });
        let endpoints=capture.then(||match (&topology.left,&topology.right) {
            (Some(left),Some(right))=>left.to_data().try_to_vec_as::<i32>().expect("edge left indices")
                .into_iter().zip(right.to_data().try_to_vec_as::<i32>().expect("edge right indices")).collect::<Vec<_>>(),
            _=>Vec::new(),
        });
        let energies=candidates.iter().zip(feature_counts).map(|(labels,counts)| {
            assert_eq!(labels.len(), b*m);
            assert!(labels.iter().all(|&label| label < r));
            debug_assert!(b.checked_mul(m).and_then(|slots|slots.checked_mul(r)).is_some_and(|labels|labels<=i32::MAX as usize),
                "flat label indices of [{b}, {m}, {r}] must fit i32");
            let selected = int(labels.iter().map(|&label| label as i32).collect(), [b*m], &device);
            let indices = int(labels.iter().enumerate().map(|(i,&label)| (i*r+label) as i32).collect(), [b*m], &device);
            let terms = local.clone().select(0, indices).select(0, topology.real.clone())
                .to_data().try_to_vec_as::<f32>().expect("FP32 local energy terms");
            let edges = match (&topology.left, &topology.right) {
                (Some(left), Some(right)) => {
                    let indices = selected.clone().select(0,left.clone()).mul_scalar(r as i32)
                        + selected.select(0,right.clone());
                    compatibility.clone().select(0,indices).to_data().try_to_vec_as::<f32>().expect("FP32 pair energy terms")
                },
                _ => Vec::new(),
            };
            if let Some(features)=&mut diagnostics {
                let mut incident=vec![0.0f64;b*m];
                for (&(left,right),&term) in endpoints.as_ref().expect("diagnostic edge endpoints").iter().zip(&edges) {
                    incident[left as usize]+=f64::from(term);incident[right as usize]+=f64::from(term);
                }
                features.incident_edge_sums.push(incident);
            }
            final_document_energies(&terms,&topology.local_ranges,&edges,&topology.edge_ranges,counts,&weights)
        }).collect();
        (energies,diagnostics)
    }

    pub fn gradient_with_factors(&self, context: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology, factors: &SoftConstraintFactors) -> Tensor<3> {
        self.gradient(context, z.clone(), topology) + factors.gradient(z, self.rule_weights.val())
    }
}

/// A polynomial feature of a nonmandatory rule: Z[left], or Z[left]·Z[right].
/// Indices address the flattened [B,M,R] label tensor; document addresses topology.documents.
#[derive(Clone, Copy, Debug)]
pub struct SoftFactor {
    pub document: usize,
    pub left: usize,
    pub right: Option<usize>,
    pub feature: usize,
}

#[derive(Clone, Debug)]
struct FactorGroup {
    ranges: DocumentRanges,
    left: Tensor<1, Int>,
    right: Option<Tensor<1, Int>>,
    feature: usize,
}

impl FactorGroup {
    fn categorical_term(&self,labels:Tensor<1,Int>,classes:usize,weights:Tensor<1>)->Tensor<1>{
        let active=|indices:Tensor<1,Int>|{
            let queries=indices.clone().div_scalar(classes as i32);
            let classes=indices-queries.clone().mul_scalar(classes as i32);
            labels.clone().select(0,queries).equal(classes).float()
        };
        let mut term=active(self.left.clone())*weights.slice([self.feature..self.feature+1]);
        if let Some(right)=&self.right{term=term*active(right.clone());}
        term
    }
}

#[derive(Clone, Debug)]
pub struct SoftConstraintFactors {
    groups: Vec<FactorGroup>,
    documents: usize,
    variables: usize,
    /// Group-concatenation order, retained on the host to prepare query CSR without readback.
    incident_endpoints: std::sync::Arc<Vec<[i32;3]>>,
    incident_cache: std::sync::Arc<parking_lot::Mutex<Option<(usize,IncidentReduction)>>>,
}

impl SoftConstraintFactors {
    pub fn new(terms: &[SoftFactor], documents: usize, variables: usize, device: &Device) -> Self {
        debug_assert!(variables<=i32::MAX as usize&&documents<=i32::MAX as usize,
            "factor variable and document indices must fit i32");
        let mut buckets:[Vec<&SoftFactor>;8]=Default::default();
        for term in terms{
            assert!(term.document<documents&&term.left<variables&&term.right.is_none_or(|i|i<variables)&&term.feature<4);
            buckets[usize::from(term.right.is_some())*4+term.feature].push(term);
        }
        let mut groups=Vec::with_capacity(8);
        let mut incident_endpoints=Vec::with_capacity(terms.len());
        for (index,mut terms) in buckets.into_iter().enumerate(){
            if terms.is_empty(){continue;}
            // Layout templates are already document ordered. The fallback remains stable
            // for callers that provide interleaved documents.
            if !terms.windows(2).all(|pair|pair[0].document<=pair[1].document){
                terms.sort_by_key(|term|term.document);
            }
            let n=terms.len();let quadratic=index>=4;let feature=index%4;
            incident_endpoints.extend(terms.iter().map(|term|[term.left as i32,
                term.right.map_or(-1,|right|right as i32),term.feature as i32]));
            groups.push(FactorGroup{
                ranges:document_ranges(terms.iter().map(|term|term.document as i32),documents),
                left:int(terms.iter().map(|t|t.left as i32).collect(),[n],device),
                right:quadratic.then(||int(terms.iter().map(|t|t.right.unwrap() as i32).collect(),[n],device)),
                feature,
            });
        }
        Self { groups, documents, variables, incident_endpoints:std::sync::Arc::new(incident_endpoints),
            incident_cache:std::sync::Arc::new(parking_lot::Mutex::new(None)) }
    }

    /// Current host-known index footprint; lazy incident indices may grow it after a shared clone is used.
    /// Size-limited caches must retain their insertion snapshot rather than recomputing eviction sizes.
    pub fn index_bytes(&self) -> usize {
        let group_bytes=self.groups.iter().map(|g| (g.left.dims()[0] + g.right.as_ref().map_or(0, |r| r.dims()[0]))
            * std::mem::size_of::<i32>()).sum::<usize>();
        group_bytes+self.incident_endpoints.len()*std::mem::size_of::<[i32;3]>()
            +self.incident_cache.lock().as_ref().map_or(0,|(_,reduction)|reduction.index_bytes())
    }

    fn sum_incident(&self,values:Vec<Tensor<1>>,classes:usize,device:&Device)->Tensor<1>{
        assert!(classes>0&&self.variables%classes==0);
        let rows=self.variables/classes*4;
        if values.is_empty(){return Tensor::zeros([rows],device);}
        let reduction={
            let mut cache=self.incident_cache.lock();
            if cache.as_ref().is_none_or(|(cached,_)|*cached!=classes){
                let destinations=self.incident_endpoints.iter().map(|&[left,right,feature]|{
                    let query=left as usize/classes;
                    (query*4+feature as usize,(right>=0).then(||right as usize/classes)
                        .filter(|&right|right!=query).map(|right|right*4+feature as usize))
                }).collect::<Vec<_>>();
                *cache=Some((classes,IncidentReduction::new(rows,&destinations,device)));
            }
            cache.as_ref().expect("prepared incident reduction").1.clone()
        };
        reduction.sum(Tensor::cat(values,0))
    }

    /// Expanded categorical reference: count active factors before applying learned weights.
    /// Training's soft polynomial below intentionally remains on its differentiable GPU path.
    fn categorical_counts(&self, z: Tensor<3>) -> Vec<[u64;4]> {
        let values = z.to_data().try_to_vec_as::<f32>().expect("categorical label state");
        assert_eq!(values.len(),self.variables);
        assert!(values.iter().all(|&value| value == 0.0 || value == 1.0));
        let mut counts = vec![[0u64;4];self.documents];
        for group in &self.groups {
            let left = group.left.to_data().try_to_vec_as::<i32>().expect("factor left indices");
            let right = group.right.as_ref().map(|indices|
                indices.to_data().try_to_vec_as::<i32>().expect("factor right indices"));
            for (document,range) in group.ranges.iter().enumerate() {
                for i in range.clone() {
                    if values[left[i] as usize] == 1.0
                        && right.as_ref().is_none_or(|right| values[right[i] as usize] == 1.0) {
                        counts[document][group.feature] = counts[document][group.feature].checked_add(1)
                            .expect("categorical factor count overflow");
                    }
                }
            }
        }
        counts
    }

    pub fn energy(&self, z: Tensor<3>, weights: Tensor<1>) -> Tensor<1> {
        let device = z.device();
        let z = z.reshape([self.variables]);
        let mut result = Tensor::zeros([self.documents], &device);
        for group in &self.groups {
            let mut term = z.clone().select(0, group.left.clone())
                * weights.clone().slice([group.feature..group.feature+1]);
            if let Some(right) = &group.right { term = term * z.clone().select(0, right.clone()); }
            result = result + sum_documents(term, &group.ranges);
        }
        result
    }

    /// Weighted rule contribution incident on each query, in type/antisymmetry/exclusion/
    /// cardinality order. A quadratic factor touching one query twice is counted once there.
    pub fn incident_terms(&self,z:Tensor<3>,weights:Tensor<1>)->Tensor<3>{
        let [b,m,r]=z.dims();let device=z.device();let z=z.reshape([self.variables]);
        let mut values=Vec::with_capacity(self.groups.len());
        for group in &self.groups{
            let mut value=z.clone().select(0,group.left.clone())
                *weights.clone().slice([group.feature..group.feature+1]);
            if let Some(right)=&group.right{value=value*z.clone().select(0,right.clone());}
            values.push(value);
        }
        self.sum_incident(values,r,&device).reshape([b,m,4])
    }

    fn energy_categorical(&self,labels:Tensor<2,Int>,classes:usize,weights:Tensor<1>)->Tensor<1>{
        let [b,m]=labels.dims();let device=labels.device();
        assert_eq!(b*m*classes,self.variables);
        let labels=labels.reshape([b*m]);
        let mut result=Tensor::zeros([self.documents],&device);
        for group in &self.groups{
            let term=group.categorical_term(labels.clone(),classes,weights.clone());
            result=result+sum_documents(term,&group.ranges);
        }
        result
    }

    fn incident_terms_categorical(&self,labels:Tensor<2,Int>,classes:usize,weights:Tensor<1>)->Tensor<3>{
        let [b,m]=labels.dims();let device=labels.device();
        assert_eq!(b*m*classes,self.variables);
        let labels=labels.reshape([b*m]);
        let mut values=Vec::with_capacity(self.groups.len());
        for group in &self.groups{
            values.push(group.categorical_term(labels.clone(),classes,weights.clone()));
        }
        self.sum_incident(values,classes,&device).reshape([b,m,4])
    }

    pub fn gradient(&self, z: Tensor<3>, weights: Tensor<1>) -> Tensor<3> {
        let shape = z.dims();
        let device = z.device();
        let z = z.reshape([self.variables]);
        let mut result = Tensor::zeros([self.variables], &device);
        for group in &self.groups {
            let weight = weights.clone().slice([group.feature..group.feature+1]).expand([group.left.dims()[0]]);
            let mut left = weight.clone();
            if let Some(right) = &group.right {
                left = left * z.clone().select(0, right.clone());
                let derivative = weight * z.clone().select(0, group.left.clone());
                result = result.select_assign(0, right.clone(), derivative, IndexingUpdateOp::Add);
            }
            result = result.select_assign(0, group.left.clone(), left, IndexingUpdateOp::Add);
        }
        result.reshape(shape)
    }
}

/// Stable softplus(m + E_gold - E_neg), with a document mask for graphs where a genuinely
/// different supervised corruption exists. Unknown silver/rated-candidate gaps have weight zero.
pub fn energy_rank_loss(gold: Tensor<1>, negative: Tensor<1>, eligible: Tensor<1>, margin: f64) -> Tensor<1> {
    assert!(margin.is_finite() && margin >= 0.0);
    let denominator = eligible.clone().sum().clamp_min(1.0);
    let inactive=eligible.clone().equal_elem(0.0);
    let gold=gold.mask_fill(inactive.clone(),0.0);
    let negative=negative.mask_fill(inactive.clone(),0.0);
    (softplus(gold-negative+margin,1.0).mask_fill(inactive,0.0)*eligible).sum()/denominator
}

/// Replace one eligible slot per document by a model-plausible non-gold label. Uniform label-set
/// targets are preserved elsewhere and all gold alternatives are excluded from negative sampling.
/// `known[flat]` must be false for every unannotated silver pair and unrated WebRED candidate.
/// Returns the corrupted distribution and one rank-loss eligibility value per topology document.
pub fn corrupt_plausible_graph<R: Rng + ?Sized>(plan: &SlotPlan, gold: &[f32], proposal: &[f32], known: &[bool], labels: usize, rng: &mut R) -> (Vec<f32>, Vec<f32>) {
    let n = plan.batch() * plan.slots_per_row();
    assert_eq!(gold.len(), n * labels);
    assert_eq!(proposal.len(), gold.len());
    assert_eq!(known.len(), n);
    let mut output = gold.to_vec();
    let eligible = document_slot_ranges(plan).map(|range|
        corrupt_document(range, gold, proposal, known, labels, &mut output, rng)).collect();
    (output, eligible)
}

/// Same corruption law, but each real document continues its own existing host RNG stream.
/// Physical row padding has no stream and no draw. Document order matches EnergyTopology.documents.
pub fn corrupt_plausible_graph_per_document<R: Rng>(plan: &SlotPlan, gold: &[f32],
    proposal: &[f32], known: &[bool], labels: usize, rngs: &mut [R]) -> (Vec<f32>, Vec<f32>) {
    let n = plan.batch() * plan.slots_per_row();
    assert_eq!(gold.len(), n * labels);
    assert_eq!(proposal.len(), gold.len());
    assert_eq!(known.len(), n);
    let ranges: Vec<_> = document_slot_ranges(plan).collect();
    assert_eq!(ranges.len(), rngs.len(), "one energy corruption RNG per real document");
    let mut output = gold.to_vec();
    let eligible = ranges.into_iter().zip(rngs).map(|(range,rng)|
        corrupt_document(range, gold, proposal, known, labels, &mut output, rng)).collect();
    (output, eligible)
}

fn document_slot_ranges(plan: &SlotPlan) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    plan.rows().iter().enumerate().flat_map(move |(row, slots)| {
        let mut start = 0;
        std::iter::from_fn(move || {
            if start == slots.len() { return None; }
            let document = slots[start].document;
            let end = slots[start..].iter().position(|slot| slot.document != document)
                .map_or(slots.len(), |offset| start + offset);
            let range = row * plan.slots_per_row() + start .. row * plan.slots_per_row() + end;
            start = end;
            Some(range)
        })
    })
}

fn corrupt_document<R: Rng + ?Sized>(range: std::ops::Range<usize>, gold: &[f32],
    proposal: &[f32], known: &[bool], labels: usize, output: &mut [f32], rng: &mut R) -> f32 {
    let choices: Vec<_> = range.filter(|&flat| known[flat]
        && gold[flat * labels..(flat + 1) * labels].iter().any(|&x| x > 0.0)
        && gold[flat * labels..(flat + 1) * labels].iter().any(|&x| x == 0.0)).collect();
    if choices.is_empty() { return 0.0; }
    let flat = choices[rng.random_range(0..choices.len())];
    let base = flat * labels;
    let allowed: Vec<_> = (0..labels).filter(|&r| gold[base + r] == 0.0).collect();
    let weights: Vec<_> = allowed.iter().map(|&r| proposal[base + r].max(0.0) as f64).collect();
    let total: f64 = weights.iter().sum();
    let label = if total > 0.0 && total.is_finite() {
        let draw = rng.random::<f64>() * total;
        let mut sum = 0.0;
        allowed[weights.iter().position(|weight| { sum += weight; sum > draw }).unwrap_or(allowed.len() - 1)]
    } else { allowed[rng.random_range(0..allowed.len())] };
    output[base..base + labels].fill(0.0);
    output[base + label] = 1.0;
    1.0
}

#[cfg(test)]
mod exp004_output_feature_tests{
    use super::*;
    use crate::{Candidates,DocumentEntities,Entity,TokenSpan};


    #[test]
    fn resolved_edges_and_factor_groups_preserve_document_and_factor_order_cpu(){
        let device=Device::ndarray().autodiff();
        let layout=dre_core::DocumentLayout::packed(vec![vec![3,2],vec![2],vec![]],5);
        let plan=SlotPlan::queries(&layout,&[vec![7,4],vec![5],vec![]]).unwrap().with_slot_padding(16);
        let mut pairs=vec![None;plan.batch()*plan.slots_per_row()];
        for (row,slots) in plan.rows().iter().enumerate(){for (query,slot) in slots.iter().enumerate(){
            pairs[row*16+query]=if query%5==3{None}else{Some(((query+slot.document)%3,(query*2)%3))};
        }}
        let topology=EnergyTopology::from_resolved_pairs(&plan,&pairs,&device);
        let mut expected=Vec::new();
        for &(row,document) in &topology.documents{
            for (query,slot) in plan.rows()[row].iter().enumerate().filter(|(_,slot)|slot.document==document){
                let left=row*16+query;let Some((a,b))=pairs[left]else{continue;};
                for (other,other_slot) in plan.rows()[row].iter().enumerate().skip(query+1){
                    if other_slot.document!=slot.document{continue;}
                    let right=row*16+other;let Some((c,d))=pairs[right]else{continue;};
                    if a==c||a==d||b==c||b==d{expected.push((left as i32,right as i32));}
                }
            }
        }
        let actual=topology.left.as_ref().unwrap().to_data().try_to_vec_as::<i32>().unwrap().into_iter()
            .zip(topology.right.as_ref().unwrap().to_data().try_to_vec_as::<i32>().unwrap()).collect::<Vec<_>>();
        assert_eq!(actual,expected);
        let terms=(0..97).map(|index|SoftFactor{document:(index*7)%3,left:index%48,
            right:(index%3!=0).then_some((index*11)%48),feature:index%4}).collect::<Vec<_>>();
        for terms in [terms.clone(),{let mut sorted=terms;sorted.sort_by_key(|factor|factor.document);sorted}]{
            let factors=SoftConstraintFactors::new(&terms,3,48,&device);
            let mut expected=Vec::new();let mut group_index=0;
            for quadratic in [false,true]{for feature in 0..4{
                let mut selected=terms.iter().filter(|factor|factor.right.is_some()==quadratic&&factor.feature==feature).collect::<Vec<_>>();
                if selected.is_empty(){continue;}
                selected.sort_by_key(|factor|factor.document);
                let group=&factors.groups[group_index];group_index+=1;
                assert_eq!(group.feature,feature);
                assert_eq!(group.ranges.to_vec(),document_ranges(selected.iter().map(|factor|factor.document as i32),3).to_vec());
                assert_eq!(group.left.to_data().try_to_vec_as::<i32>().unwrap(),selected.iter().map(|factor|factor.left as i32).collect::<Vec<_>>());
                assert_eq!(group.right.as_ref().map(|right|right.to_data().try_to_vec_as::<i32>().unwrap()),
                    quadratic.then(||selected.iter().map(|factor|factor.right.unwrap() as i32).collect::<Vec<_>>()));
                expected.extend(selected.iter().map(|factor|[factor.left as i32,factor.right.map_or(-1,|right|right as i32),feature as i32]));
            }}
            assert_eq!(*factors.incident_endpoints,expected);
        }
    }

    #[test]
    fn categorical_energy_features_and_projected_energy_match_dense_values_and_gradients_cpu(){
        let device=Device::ndarray().autodiff();
        let entities=|n|DocumentEntities{entities:(0..n).map(|i|Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        let plan=SlotPlan::new(&dre_core::DocumentLayout::packed(vec![vec![3,2],vec![2],vec![]],5),
            &[vec![entities(3),entities(2)],vec![entities(2)],vec![]],&Candidates::AllOrderedPairs).unwrap().with_slot_padding(10);
        let topology=EnergyTopology::from_plan(&plan,&device);
        let (b,m,r)=(plan.batch(),plan.slots_per_row(),4);
        let choices=(0..b*m).map(|i|(i*3+1)%r).collect::<Vec<_>>();
        let mut one_hot=vec![0.0f32;b*m*r];
        for (i,&label) in choices.iter().enumerate(){one_hot[i*r+label]=1.0;}
        let mut factors=Vec::new();
        for (document,&(row,doc)) in topology.documents.iter().enumerate(){
            let flats=plan.rows()[row].iter().enumerate().filter_map(|(query,slot)|
                (slot.document==doc).then_some(row*m+query)).collect::<Vec<_>>();
            let first=flats[0];let last=*flats.last().unwrap();
            let left=first*r+choices[first];let right=last*r+choices[last];
            factors.extend([
                SoftFactor{document,left,right:None,feature:0},
                SoftFactor{document,left,right:Some(right),feature:1},
                SoftFactor{document,left,right:Some(right),feature:1},
                SoftFactor{document,left,right:Some(left),feature:2},
                SoftFactor{document,left,right:Some(last*r+(choices[last]+1)%r),feature:3},
                SoftFactor{document,left,right:Some(right),feature:3},
            ]);
        }
        let factors=SoftConstraintFactors::new(&factors,topology.documents.len(),b*m*r,&device);
        let mut model=EnergyGuidanceConfig::new(2,r).init(&device);
        // Dyadic fixtures make the old and gathered operation orders exactly comparable in FP32.
        model.local.weight=Param::from_tensor(Tensor::from_data(
            TensorData::new((0..2*r).map(|i|(i as f32-3.0)/8.0).collect::<Vec<_>>(),[2,r]),&device));
        model.local.bias=Some(Param::from_tensor(Tensor::from_floats([0.25,-0.5,0.75,0.125],&device)));
        model.interaction.weight=Param::from_tensor(Tensor::from_data(
            TensorData::new((0..r*r).map(|i|(i as f32-5.0)/16.0).collect::<Vec<_>>(),[r,r]),&device));
        model.rule_weights=Param::from_tensor(Tensor::from_floats([0.25,-0.5,0.75,0.125],&device));
        let host=|tensor:Tensor<1>|tensor.to_data().try_to_vec_as::<f32>().unwrap();
        for projected in [false,true]{
            let run=|categorical:bool,cached:bool|{
                let context=Tensor::<3>::from_data(TensorData::new(
                    (0..b*m*2).map(|i|((i%11) as f32-5.0)/16.0).collect::<Vec<_>>(),[b,m,2]),&device).require_grad();
                let labels=int(choices.iter().map(|&label|label as i32).collect(),[b,m],&device);
                let z=Tensor::<3>::from_data(TensorData::new(one_hot.clone(),[b,m,r]),&device);
                let (values,loss)=if projected{
                    let local=model.local.forward(topology.zero_padding(context.clone()));
                    let energy=if categorical{
                        model.forward_projected_categorical_with_factors(local,labels,&topology,&factors)
                    }else{model.forward_projected_with_factors(local,z,&topology,&factors)};
                    (vec![host(energy.clone())],energy.square().sum())
                }else{
                    let (local,terms)=if categorical{
                        if cached{
                            let local=model.local.forward(topology.zero_padding(context.clone()));
                            model.output_features_categorical_from_local(local,labels,&topology,&factors)
                        }else{model.output_features_categorical(context.clone(),labels,&topology,&factors)}
                    }else{model.output_features(context.clone(),z,&topology,&factors)};
                    (vec![host(local.clone().flatten(0,2)),host(terms.clone().flatten(0,2))],
                        local.square().sum()+terms.square().sum())
                };
                let gradients=loss.backward();
                let mut observed=values;
                observed.push(host(context.grad(&gradients).unwrap().flatten(0,2)));
                for parameter in [model.local.weight.val(),model.interaction.weight.val()]{
                    observed.push(host(parameter.grad(&gradients).unwrap().flatten(0,1)));
                }
                for parameter in [model.local.bias.as_ref().unwrap().val(),model.rule_weights.val()]{
                    observed.push(host(parameter.grad(&gradients).unwrap()));
                }
                assert!(observed.iter().flatten().all(|value|value.is_finite()));
                observed
            };
            let categorical=run(true,false);
            assert_eq!(categorical,run(false,false),"categorical and dense values/actual parameter and context gradients; projected={projected}");
            if !projected{
                assert_eq!(categorical,run(true,true),"cached local values and actual parameter/context gradients");
            }
        }
    }
    #[test]
    fn exp004_output_energy_features_are_actual_local_incident_and_weighted_rule_terms(){
        let device=Device::ndarray();
        let layout=dre_core::DocumentLayout::one_document_per_row(&[2],2);
        let docs=vec![vec![DocumentEntities{entities:vec![
            Entity::provided(vec![TokenSpan::new(0,1)]),Entity::provided(vec![TokenSpan::new(1,2)]),
        ]}]];
        let plan=SlotPlan::new(&layout,&docs,&Candidates::AllOrderedPairs).unwrap();
        let topology=EnergyTopology::from_plan(&plan,&device);
        let mut model=EnergyGuidanceConfig::new(4,3).init(&device);
        model.local.weight=Param::from_tensor(Tensor::zeros([4,3],&device));
        model.local.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(vec![0.5,1.0,2.0],[3]),&device)));
        model.interaction.weight=Param::from_tensor(Tensor::from_data(TensorData::new(
            vec![0.0,0.0,0.0,0.0,0.0,3.0,0.0,3.0,0.0],[3,3]),&device));
        model.rule_weights=Param::from_tensor(Tensor::from_data(TensorData::new(vec![1.0,2.0,3.0,4.0],[4]),&device));
        let z=Tensor::from_data(TensorData::new(vec![0.0,1.0,0.0,0.0,0.0,1.0],[1,2,3]),&device);
        let factors=SoftConstraintFactors::new(&[
            SoftFactor{document:0,left:1,right:None,feature:0},
            SoftFactor{document:0,left:1,right:Some(5),feature:1},
            SoftFactor{document:0,left:1,right:Some(1),feature:2},
            SoftFactor{document:0,left:1,right:Some(5),feature:3},
        ],1,6,&device);
        let (local,terms)=model.output_features(Tensor::zeros([1,2,4],&device),z.clone(),&topology,&factors);
        assert_eq!(local.to_data().try_to_vec_as::<f32>().unwrap(),vec![0.5,1.0,2.0,0.5,1.0,2.0]);
        assert_eq!(terms.to_data().try_to_vec_as::<f32>().unwrap(),vec![3.0,1.0,2.0,3.0,4.0,3.0,0.0,2.0,0.0,4.0]);
        let categorical=int(vec![1,2],[1,2],&device);
        let (gathered_local,gathered_terms)=model.output_features_categorical(
            Tensor::zeros([1,2,4],&device),categorical.clone(),&topology,&factors);
        assert_eq!(gathered_local.to_data().try_to_vec_as::<f32>().unwrap(),local.to_data().try_to_vec_as::<f32>().unwrap());
        assert_eq!(gathered_terms.to_data().try_to_vec_as::<f32>().unwrap(),terms.to_data().try_to_vec_as::<f32>().unwrap());
        let separate=EnergyTopology::from_resolved_pairs(&plan,&[Some((0,1)),Some((2,3))],&device);
        let empty=SoftConstraintFactors::new(&[],1,6,&device);
        let (_,terms)=model.output_features(Tensor::zeros([1,2,4],&device),z,&separate,&empty);
        assert!(terms.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==0.0));
        let (_,categorical_terms)=model.output_features_categorical(
            Tensor::zeros([1,2,4],&device),categorical,&separate,&empty);
        assert_eq!(categorical_terms.to_data().try_to_vec_as::<f32>().unwrap(),terms.to_data().try_to_vec_as::<f32>().unwrap());
    }
    #[test]
    fn exp004_resolved_graph_edges_use_actual_endpoint_sharing_without_placeholder_edges(){
        let device=Device::ndarray();
        let plan=SlotPlan::queries(&dre_core::DocumentLayout::one_document_per_row(&[2],2),&[vec![5]]).unwrap();
        let mut pairs=vec![None;plan.batch()*plan.slots_per_row()];
        pairs[..5].copy_from_slice(&[Some((0,1)),Some((1,2)),Some((0,0)),None,Some((3,3))]);
        let graph=EnergyTopology::from_resolved_pairs(&plan,&pairs,&device);
        assert_eq!(graph.left.unwrap().to_data().try_to_vec_as::<i32>().unwrap(),vec![0,0]);
        assert_eq!(graph.right.unwrap().to_data().try_to_vec_as::<i32>().unwrap(),vec![1,2]);
        for (index,pair) in pairs.iter_mut().enumerate().take(5){*pair=Some((2*index,2*index+1));}
        let graph=EnergyTopology::from_resolved_pairs(&plan,&pairs,&device);
        assert!(graph.left.is_none()&&graph.right.is_none());
    }
}

#[cfg(test)]
mod incident_reduction_tests{
    use super::*;
    use crate::{Candidates,DocumentEntities,Entity,TokenSpan};

    fn host<const D:usize>(value:Tensor<D>)->Vec<f32>{
        value.to_data().try_to_vec_as::<f32>().unwrap()
    }

    fn close(actual:&[Vec<f32>],reference:&[Vec<f32>]){
        assert_eq!(actual.len(),reference.len());
        for (group,(actual,reference)) in actual.iter().zip(reference).enumerate(){
            assert_eq!(actual.len(),reference.len());
            for (index,(&actual,&reference)) in actual.iter().zip(reference).enumerate(){
                // CSR sums and projecting once per query may reassociate FP32 additions.
                let tolerance=1e-5+1e-4*reference.abs();
                assert!(actual.is_finite()&&reference.is_finite()&&(actual-reference).abs()<=tolerance,
                    "group {group}, index {index}: {actual} != {reference}, tolerance={tolerance}");
            }
        }
    }

    /// Independent copy of the previous indexed-add path, including same-query right masking.
    fn old_rules(factors:&SoftConstraintFactors,z:Tensor<3>,labels:Option<Tensor<2,Int>>,weights:Tensor<1>)->Tensor<3>{
        let [b,m,r]=z.dims();let device=z.device();let z=z.reshape([factors.variables]);
        let mut result=Tensor::zeros([b*m*4],&device);
        for group in &factors.groups{
            let left=group.left.clone().div_scalar(r as i32);
            let value=if let Some(labels)=&labels{
                group.categorical_term(labels.clone().reshape([b*m]),r,weights.clone())
            }else{
                let value=z.clone().select(0,group.left.clone())
                    *weights.clone().slice([group.feature..group.feature+1]);
                match &group.right{Some(right)=>value*z.clone().select(0,right.clone()),None=>value}
            };
            result=result.select_assign(0,left.clone().mul_scalar(4).add_scalar(group.feature as i32),value.clone(),IndexingUpdateOp::Add);
            if let Some(right)=&group.right{
                let right=right.clone().div_scalar(r as i32);
                let value=value.mask_fill(left.equal(right.clone()),0.0);
                result=result.select_assign(0,right.mul_scalar(4).add_scalar(group.feature as i32),value,IndexingUpdateOp::Add);
            }
        }
        result.reshape([b,m,4])
    }

    fn old_features(model:&EnergyGuidance,context:Tensor<3>,z:Tensor<3>,labels:Option<Tensor<2,Int>>,
        topology:&EnergyTopology,factors:&SoftConstraintFactors)->(Tensor<3>,Tensor<3>){
        let [b,m,r]=z.dims();let device=z.device();
        let local=topology.zero_padding(model.local.forward(topology.zero_padding(context)));
        let z=topology.zero_padding(z);let flat=z.clone().reshape([b*m,r]);
        let mut incident=Tensor::zeros([b*m],&device);
        if let (Some(left),Some(right))=(&topology.left,&topology.right){
            let edge=if let Some(labels)=&labels{
                model.categorical_edge_terms(labels.clone(),r,topology).unwrap()
            }else{
                (flat.clone().select(0,left.clone()).matmul(model.compatibility())
                    *flat.select(0,right.clone())).sum_dim(1).reshape([left.dims()[0]])
            };
            incident=incident.select_assign(0,left.clone(),edge.clone(),IndexingUpdateOp::Add)
                .select_assign(0,right.clone(),edge,IndexingUpdateOp::Add);
        }
        let rules=old_rules(factors,z,labels,model.rule_weights.val());
        (local,Tensor::cat(vec![incident.reshape([b,m,1]),rules],2))
    }

    fn compare_features(device:&Device){
        let entities=|n|DocumentEntities{entities:(0..n).map(|i|
            Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
        // A high-degree document, another packed document, a two-query document and an empty row.
        let plan=SlotPlan::new(&dre_core::DocumentLayout::packed(vec![vec![10,3],vec![2],vec![]],13),
            &[vec![entities(10),entities(3)],vec![entities(2)],vec![]],&Candidates::AllOrderedPairs)
            .unwrap().with_slot_padding(100);
        let topology=EnergyTopology::from_plan(&plan,device);
        assert!(plan.max_degree()>32);
        let (b,m,r)=(plan.batch(),plan.slots_per_row(),5);
        let mut context=vec![f32::NAN;b*m*3];
        let mut soft=vec![f32::NAN;b*m*r];
        let choices=(0..b*m).map(|i|(i*3+1)%r).collect::<Vec<_>>();
        let mut one_hot=vec![f32::NAN;b*m*r];
        for (row,slots) in plan.rows().iter().enumerate(){for query in 0..slots.len(){
            let flat=row*m+query;
            for channel in 0..3{context[flat*3+channel]=((flat*7+channel*3)%29) as f32/37.0-0.4;}
            for label in 0..r{
                soft[flat*r+label]=(1+(flat*3+label*5)%11) as f32/41.0;
                one_hot[flat*r+label]=if label==choices[flat]{1.0}else{0.0};
            }
        }}
        let mut terms=Vec::new();
        for (document,&(row,doc)) in topology.documents.iter().enumerate(){
            let flats=plan.rows()[row].iter().enumerate().filter_map(|(query,slot)|
                (slot.document==doc).then_some(row*m+query)).collect::<Vec<_>>();
            let first=flats[0];let last=*flats.last().unwrap();
            for &query in &flats{
                let left=query*r+choices[query];
                let right=last*r+choices[last];
                terms.extend([
                    SoftFactor{document,left,right:None,feature:0},
                    SoftFactor{document,left,right:None,feature:1},
                    SoftFactor{document,left,right:Some(right),feature:1},
                    SoftFactor{document,left,right:Some(right),feature:1},
                    SoftFactor{document,left,right:Some(left),feature:2},
                    // Two different label variables of one query still count only once there.
                    SoftFactor{document,left,right:Some(query*r+(choices[query]+1)%r),feature:2},
                    SoftFactor{document,left,right:Some(first*r+choices[first]),feature:3},
                    SoftFactor{document,left:query*r+(choices[query]+1)%r,right:None,feature:3},
                ]);
            }
        }
        let factors=SoftConstraintFactors::new(&terms,topology.documents.len(),b*m*r,device);
        let clone=factors.clone();
        assert!(std::sync::Arc::ptr_eq(&factors.incident_cache,&clone.incident_cache));
        let mut model=EnergyGuidanceConfig::new(3,r).init(device);
        model.local.weight=Param::from_tensor(Tensor::from_data(TensorData::new(
            (0..3*r).map(|i|(i as f32-4.0)/17.0).collect::<Vec<_>>(),[3,r]),device));
        model.local.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(
            (0..r).map(|i|(i as f32-2.0)/23.0).collect::<Vec<_>>(),[r]),device)));
        model.interaction.weight=Param::from_tensor(Tensor::from_data(TensorData::new(
            (0..r*r).map(|i|((i*7%19) as f32-9.0)/29.0).collect::<Vec<_>>(),[r,r]),device));
        model.rule_weights=Param::from_tensor(Tensor::from_floats([0.17,-0.23,0.31,0.11],device));
        for categorical in [false,true]{
            let run=|old:bool|{
                let context=Tensor::<3>::from_data(TensorData::new(context.clone(),[b,m,3]),device).require_grad();
                let z=Tensor::<3>::from_data(TensorData::new(
                    if categorical{one_hot.clone()}else{soft.clone()},[b,m,r]),device).require_grad();
                let labels=categorical.then(||int(choices.iter().map(|&label|label as i32).collect(),[b,m],device));
                let (local,features)=if old{
                    old_features(&model,context.clone(),z.clone(),labels,&topology,&factors)
                }else if let Some(labels)=labels{
                    model.output_features_categorical(context.clone(),labels,&topology,&clone)
                }else{model.output_features(context.clone(),z.clone(),&topology,&clone)};
                let mut observed=vec![host(local.clone()),host(features.clone())];
                let gradients=(local.square().sum()+features.square().sum()).backward();
                let context_gradient=host(context.grad(&gradients).unwrap());
                for (row,slots) in plan.rows().iter().enumerate(){for query in slots.len()..m{
                    assert!(context_gradient[(row*m+query)*3..(row*m+query+1)*3].iter().all(|&v|v==0.0));
                }}
                observed.push(context_gradient);
                if !categorical{
                    let gradient=host(z.grad(&gradients).unwrap());
                    for (row,slots) in plan.rows().iter().enumerate(){for query in slots.len()..m{
                        assert!(gradient[(row*m+query)*r..(row*m+query+1)*r].iter().all(|&v|v==0.0));
                    }}
                    observed.push(gradient);
                }
                for parameter in [model.local.weight.val(),model.interaction.weight.val()]{
                    observed.push(host(parameter.grad(&gradients).unwrap()));
                }
                for parameter in [model.local.bias.as_ref().unwrap().val(),model.rule_weights.val()]{
                    observed.push(host(parameter.grad(&gradients).unwrap()));
                }
                observed
            };
            let reference=run(true);
            let actual=run(false);
            close(&actual,&reference);
            // Reusing both topology and cloned factor caches must be deterministic.
            assert_eq!(actual,run(false));
        }
        assert_eq!(factors.incident_cache.lock().as_ref().unwrap().0,r);
    }

    fn compare_reduction(device:&Device){
        for terms in [1,7,4099]{
            let destinations=(0..terms).map(|term|
                (if term%3==0{0}else{term%11},(term%2==0).then_some(term%7))).collect::<Vec<_>>();
            let reduction=IncidentReduction::new(13,&destinations,device);
            let values=(0..terms).map(|i|((i*17%101) as f32-50.0)/64.0).collect::<Vec<_>>();
            let input=Tensor::<1>::from_data(TensorData::new(values.clone(),[terms]),device).require_grad();
            let output=reduction.sum(input.clone());
            let mut expected=vec![0.0f64;13];
            for (&value,&(left,right)) in values.iter().zip(&destinations){
                expected[left]+=f64::from(value);
                if let Some(right)=right{expected[right]+=f64::from(value);}
            }
            assert_eq!(host(output.clone()),expected.into_iter().map(|v|v as f32).collect::<Vec<_>>());
            let upstream=(0..13).map(|row|row as f32/8.0-0.25).collect::<Vec<_>>();
            let gradients=(output*Tensor::from_data(TensorData::new(upstream.clone(),[13]),device)).sum().backward();
            let expected=destinations.iter().map(|&(left,right)|upstream[left]+right.map_or(0.0,|right|upstream[right])).collect::<Vec<_>>();
            assert_eq!(host(input.grad(&gradients).unwrap()),expected);
        }
        for rows in [0,9]{
            let empty=IncidentReduction::new(rows,&[],device).sum(Tensor::zeros([0],device));
            assert_eq!(host(empty),vec![0.0;rows]);
        }
    }

    #[test]
    fn incident_csr_values_gradients_multiplicity_and_empty_rows_cpu(){
        compare_reduction(&Device::ndarray().autodiff());
    }

    #[test]
    fn incident_csr_soft_categorical_features_match_old_values_and_all_gradients_cpu(){
        compare_features(&Device::ndarray().autodiff());
    }

    #[test]
    fn incident_csr_factor_cache_rebuilds_for_changed_label_axis_cpu(){
        let device=Device::ndarray().autodiff();
        let factors=SoftConstraintFactors::new(&[
            SoftFactor{document:0,left:1,right:Some(2),feature:1},
            SoftFactor{document:0,left:1,right:Some(1),feature:2},
            SoftFactor{document:0,left:5,right:None,feature:0},
        ],1,12,&device);
        for classes in [3,2,3]{
            let z=Tensor::from_data(TensorData::new((0..12).map(|i|i as f32/16.0).collect::<Vec<_>>(),[1,12/classes,classes]),&device);
            let weights=Tensor::from_floats([0.25,-0.5,0.75,0.125],&device);
            assert_eq!(host(factors.incident_terms(z.clone(),weights.clone())),host(old_rules(&factors,z,None,weights)));
            assert_eq!(factors.incident_cache.lock().as_ref().unwrap().0,classes);
        }
    }

    #[test]
    #[cfg(feature="cuda")]
    #[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
    fn incident_csr_values_gradients_and_features_cuda(){
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();
        compare_reduction(&device);
        compare_features(&device);
    }
}
