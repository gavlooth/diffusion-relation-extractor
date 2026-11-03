//! Learned source-grounded assertion representations and source-known equivalence targets.
use burn::nn::{Linear,LinearConfig};
use burn::prelude::*;
use burn::tensor::{IndexingUpdateOp,activation::gelu};
use std::collections::BTreeMap;
use crate::learned_output::{KnownBinaryTargets,LEARNED_OUTPUT_CHUNK,symmetric_features};

pub const DUPLICATE_GEOMETRY_FEATURES:usize=5;
/// Cached per-tuple bottleneck; pair work is independent of encoder/relation width.
pub const DUPLICATE_TUPLE_WIDTH:usize=64;
pub const DUPLICATE_PAIR_WIDTH:usize=128;

#[derive(Config,Debug)]
pub struct DuplicateFactDetectorConfig {pub hidden:usize}
impl DuplicateFactDetectorConfig {pub fn init(&self,device:&Device)->DuplicateFactDetector {DuplicateFactDetector::new(self.hidden,device)}}
#[derive(Module,Debug)]
pub struct DuplicateFactDetector {pub unary:Linear,pub pair:Linear,pub output:Linear,hidden:usize}
impl DuplicateFactDetector {
    pub fn new(hidden:usize,device:&Device)->Self {
        assert!(hidden>0);
        Self {unary:LinearConfig::new(4*hidden,DUPLICATE_TUPLE_WIDTH).init(device),
            pair:LinearConfig::new(3*DUPLICATE_TUPLE_WIDTH+DUPLICATE_GEOMETRY_FEATURES,DUPLICATE_PAIR_WIDTH).init(device),
            output:LinearConfig::new(DUPLICATE_PAIR_WIDTH,1).with_initializer(burn::nn::Initializer::Zeros).init(device),
            hidden}
    }
    /// Detached query hidden, grounded subject/object pools and the exact relation
    /// marginal expectation over runtime semantic vectors form four H-wide blocks.
    /// Encode each tuple once, then score symmetric pairs without an all-pairs bank.
    pub fn forward(&self,base:Tensor<2>,left:Tensor<1,Int>,right:Tensor<1,Int>,geometry:Tensor<2>)->Tensor<1> {
        let pairs=left.dims()[0];assert_eq!(right.dims(),[pairs]);assert_eq!(geometry.dims(),[pairs,DUPLICATE_GEOMETRY_FEATURES]);
        let [rows,width]=base.dims();assert_eq!(width,4*self.hidden);
        if pairs==0 {return Tensor::zeros([0],&base.device());}
        // Unknown pair rows were selected out by loss(). Sanitize unused tuple rows
        // before the unary matmul, so unobserved NaNs cannot enter its weight adjoint.
        let device=base.device();
        let used=Tensor::<1,Int>::zeros([rows],&device)
            .select_assign(0,left.clone(),Tensor::<1,Int>::ones([pairs],&device),IndexingUpdateOp::Add)
            .select_assign(0,right.clone(),Tensor::<1,Int>::ones([pairs],&device),IndexingUpdateOp::Add)
            .equal_elem(0).reshape([rows,1]).expand([rows,width]);
        let encoded=self.prepare(base.mask_fill(used,0.0));
        self.forward_prepared(encoded,left,right,geometry)
    }
    /// Cache one tuple bottleneck per touched candidate during terminal search.
    /// Training removes unknown rows before calling this same projection.
    pub fn prepare(&self,base:Tensor<2>)->Tensor<2> {
        assert_eq!(base.dims()[1],4*self.hidden);
        gelu(self.unary.forward(base))
    }
    /// Pair tiles over previously encoded tuples; never repeats the unary MLP.
    pub fn forward_prepared(&self,encoded:Tensor<2>,left:Tensor<1,Int>,right:Tensor<1,Int>,geometry:Tensor<2>)->Tensor<1> {
        let pairs=left.dims()[0];assert_eq!(right.dims(),[pairs]);assert_eq!(geometry.dims(),[pairs,DUPLICATE_GEOMETRY_FEATURES]);
        assert_eq!(encoded.dims()[1],DUPLICATE_TUPLE_WIDTH);
        if pairs==0{return Tensor::zeros([0],&encoded.device());}
        let mut outputs=Vec::with_capacity(pairs.div_ceil(LEARNED_OUTPUT_CHUNK));
        for first in (0..pairs).step_by(LEARNED_OUTPUT_CHUNK) {
            let end=(first+LEARNED_OUTPUT_CHUNK).min(pairs);
            let a=encoded.clone().select(0,left.clone().slice([first..end]));
            let b=encoded.clone().select(0,right.clone().slice([first..end]));
            let input=Tensor::cat(vec![symmetric_features(a,b),geometry.clone().slice([first..end])],1);
            outputs.push(self.output.forward(gelu(self.pair.forward(input))).reshape([end-first]));
        }
        if outputs.len()==1 {outputs.pop().unwrap()}else{Tensor::cat(outputs,0)}
    }
    /// Unknown pair rows are removed before their endpoint features enter the neural network.
    pub fn loss(&self,base:Tensor<2>,left:Tensor<1,Int>,right:Tensor<1,Int>,geometry:Tensor<2>,targets:&KnownBinaryTargets)->Tensor<1> {
        let prepared=targets.prepare(&base.device());let pairs=left.dims()[0];
        assert_eq!(prepared.original_rows,pairs);assert_eq!(right.dims(),[pairs]);assert_eq!(geometry.dims(),[pairs,DUPLICATE_GEOMETRY_FEATURES]);
        if prepared.count==0 {return Tensor::zeros([1],&base.device());}
        let (left,right,geometry)=match &prepared.indices {
            Some(indices)=>(left.select(0,indices.clone()),right.select(0,indices.clone()),geometry.select(0,indices.clone())),
            None=>(left,right,geometry),
        };
        prepared.bce(self.forward(base,left,right,geometry))
    }
}

/// Canonical identity is assigned only by the exact source-alias matcher for a known gold relation.
#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash,PartialOrd,Ord)]
pub struct GoldTriple {pub document:usize,pub subject:usize,pub object:usize,pub relation:usize}

pub fn duplicate_targets(identities:&[Option<GoldTriple>],pairs:&[(usize,usize)])->KnownBinaryTargets {
    let mut labels=Vec::with_capacity(pairs.len());let mut weights=Vec::with_capacity(pairs.len());
    for &(left,right) in pairs {
        assert!(left<identities.len()&&right<identities.len()&&left!=right);
        match (identities[left],identities[right]) {
            (Some(a),Some(b))=>{assert_eq!(a.document,b.document,"duplicate pair crosses documents");labels.push(if a==b {1.0}else{0.0});weights.push(1.0);}
            _=>{labels.push(0.0);weights.push(0.0);}
        }
    }
    KnownBinaryTargets {labels,weights}
}

/// Original source byte intervals remain unchanged when linked outputs share one representative.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub struct FactLocation {
    pub document:usize,pub subject:(usize,usize),pub object:(usize,usize),pub relation:usize,
    pub document_bytes:usize,pub source_index:usize,
}
impl FactLocation {
    fn validate(&self) {
        assert!(self.subject.0<self.subject.1&&self.subject.1<=self.document_bytes);
        assert!(self.object.0<self.object.1&&self.object.1<=self.document_bytes);
    }
}
pub fn within_document_fact_pairs(facts:&[FactLocation])->Vec<(usize,usize)> {
    debug_assert!(facts.len()<=i32::MAX as usize,"duplicate fact rows exceed endpoint index representation");
    let mut documents=BTreeMap::<usize,Vec<usize>>::new();
    for (index,fact) in facts.iter().enumerate() {fact.validate();documents.entry(fact.document).or_default().push(index);}
    let count=documents.values().map(|rows|rows.len()*(rows.len().saturating_sub(1))/2).sum();
    let mut pairs=Vec::with_capacity(count);
    for rows in documents.values() {for left in 0..rows.len() {for right in left+1..rows.len() {pairs.push((rows[left],rows[right]));}}}
    debug_assert!(pairs.iter().all(|&(left,right)|left<facts.len()&&right<facts.len()&&left<right),"duplicate pair endpoint outside fact rows");
    pairs
}
fn intersection_over_union(left:(usize,usize),right:(usize,usize))->f32 {
    let intersection=left.1.min(right.1).saturating_sub(left.0.max(right.0));
    let union=(left.1-left.0) as f64+(right.1-right.0) as f64-intersection as f64;
    (intersection as f64/union) as f32
}
/// S/O IoU, normalized mean absolute S/O boundary distance, and equal selected relation indicator.
pub fn duplicate_geometry(facts:&[FactLocation],pairs:&[(usize,usize)],device:&Device)->Tensor<2> {
    let mut values=Vec::with_capacity(pairs.len()*DUPLICATE_GEOMETRY_FEATURES);
    for fact in facts {fact.validate();}
    for &(left,right) in pairs {
        let a=&facts[left];let b=&facts[right];assert_eq!(a.document,b.document);assert_eq!(a.document_bytes,b.document_bytes);
        let denominator=2.0*a.document_bytes as f64;
        let distance=|left:(usize,usize),right:(usize,usize)|
            ((left.0.abs_diff(right.0) as f64+left.1.abs_diff(right.1) as f64)/denominator) as f32;
        values.extend([intersection_over_union(a.subject,b.subject),intersection_over_union(a.object,b.object),
            distance(a.subject,b.subject),distance(a.object,b.object),if a.relation==b.relation {1.0}else{0.0}]);
    }
    Tensor::from_data(TensorData::new(values,[pairs.len(),DUPLICATE_GEOMETRY_FEATURES]),device)
}


#[cfg(test)]
mod tests {
    use super::*;
    fn tensor(values:Vec<f32>,shape:[usize;2],device:&Device)->Tensor<2> {Tensor::from_data(TensorData::new(values,shape),device)}
    #[test]
    fn exp004_duplicate_features_and_inference_are_symmetric_cpu() {
        let device=Device::ndarray();let mut model=DuplicateFactDetector::new(2,&device);
        model.output.weight=burn::module::Param::from_tensor(Tensor::full([DUPLICATE_PAIR_WIDTH,1],0.1,&device));
        let base=tensor((0..16).map(|index|(index as f32-7.0)/11.0).collect(),[2,8],&device);
        let left=crate::plan::int(vec![0],[1],&device);let right=crate::plan::int(vec![1],[1],&device);
        let geometry=tensor(vec![0.4,0.6,0.1,0.2,1.0],[1,5],&device);
        assert_eq!(model.forward(base.clone(),left.clone(),right.clone(),geometry.clone()).to_data(),model.forward(base,right,left,geometry).to_data());
    }
    #[test]
    fn exp004_duplicate_targets_never_turn_unknown_matches_into_negatives() {
        let a=GoldTriple {document:0,subject:1,object:2,relation:3};let b=GoldTriple {relation:4,..a};
        let targets=duplicate_targets(&[Some(a),Some(a),Some(b),None],&[(0,1),(0,2),(0,3)]);
        assert_eq!(targets.labels,vec![1.0,0.0,0.0]);assert_eq!(targets.weights,vec![1.0,1.0,0.0]);
    }
    #[test]
    fn exp004_duplicate_unknown_pairs_are_selected_before_neural_forward() {
        let device=Device::ndarray().autodiff();let model=DuplicateFactDetector::new(2,&device);
        let mut values=(0..24).map(|index|(index as f32-8.0)/17.0).collect::<Vec<_>>();values[16..].fill(f32::NAN);
        let base=tensor(values,[3,8],&device).require_grad();let geometry=tensor(vec![0.4,0.6,0.1,0.2,1.0,f32::NAN,f32::NAN,f32::NAN,f32::NAN,f32::NAN],[2,5],&device).require_grad();
        let loss=model.loss(base.clone(),crate::plan::int(vec![0,0],[2],&device),crate::plan::int(vec![1,2],[2],&device),geometry.clone(),
            &KnownBinaryTargets {labels:vec![1.0,f32::NAN],weights:vec![1.0,0.0]});
        assert!(loss.to_data().try_to_vec_as::<f32>().unwrap()[0].is_finite());let gradients=loss.backward();
        assert!(base.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()[16..].iter().all(|&value|value==0.0));
        assert!(geometry.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()[5..].iter().all(|&value|value==0.0));
    }
    #[test]
    fn exp004_duplicate_all_unknown_keeps_parameters_out_of_optimizer_updates() {
        let device=Device::ndarray().autodiff();let model=DuplicateFactDetector::new(2,&device);
        let base=tensor(vec![f32::NAN;16],[2,8],&device).require_grad();
        let geometry=tensor(vec![f32::NAN;5],[1,5],&device).require_grad();
        let loss=model.loss(base.clone(),crate::plan::int(vec![0],[1],&device),crate::plan::int(vec![1],[1],&device),geometry.clone(),
            &KnownBinaryTargets {labels:vec![f32::NAN],weights:vec![0.0]});
        assert_eq!(loss.to_data().try_to_vec_as::<f32>().unwrap(),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();let gradients=(loss+anchor.sum()).backward();
        assert!(base.grad(&gradients).is_none()&&geometry.grad(&gradients).is_none());
        assert!(model.output.weight.val().grad(&gradients).is_none()&&model.unary.weight.val().grad(&gradients).is_none());
    }
    #[test]
    fn exp004_duplicate_degenerate_geometry_and_gradients_are_finite_cpu() {
        // One-byte, identical, nested, adjacent and disjoint subject/object spans in a 4-byte document.
        let fact=|subject:(usize,usize),object:(usize,usize),relation:usize,source_index:usize|
            FactLocation {document:0,subject,object,relation,document_bytes:4,source_index};
        let facts=vec![fact((0,1),(1,2),0,0),fact((0,1),(1,2),0,1),fact((0,4),(3,4),1,2),fact((2,3),(0,1),0,3)];
        let pairs=within_document_fact_pairs(&facts);
        assert_eq!(pairs,vec![(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]);
        let device=Device::ndarray().autodiff();
        let geometry=duplicate_geometry(&facts,&pairs,&device);
        let values=geometry.to_data().try_to_vec_as::<f32>().unwrap();
        assert!(values.iter().all(|value|value.is_finite()&&(0.0..=1.0).contains(value)));
        // Identical one-byte spans: IoU 1, distance 0. Nested (0,1) in (0,4): IoU 1/4. Adjacent or disjoint: IoU 0.
        // Distances are (|Δstart|+|Δend|)/(2·document_bytes).
        assert_eq!(&values[0..5],&[1.0,1.0,0.0,0.0,1.0]);
        assert_eq!(&values[5..10],&[0.25,0.0,0.375,0.5,0.0]);
        assert_eq!(&values[10..15],&[0.0,0.0,0.5,0.25,1.0]);
        // A zero-length span is rejected before any geometry is computed.
        let mut empty=facts.clone();empty[3].subject=(2,2);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(||duplicate_geometry(&empty,&[(0,3)],&Device::ndarray()))).is_err());

        // Identical semantic tuple rows (|a−b| = 0) still give finite loss and gradients.
        let model=DuplicateFactDetector::new(2,&device);
        let row=|seed:f32|vec![seed,-seed,0.5*seed,0.25,-0.75,seed*seed,1.0,0.0];
        let base=tensor([row(0.3),row(0.3),row(-1.2),row(0.0)].concat(),[4,8],&device).require_grad();
        let geometry=geometry.require_grad();
        let left=crate::plan::int(pairs.iter().map(|pair|pair.0 as i32).collect(),[pairs.len()],&device);
        let right=crate::plan::int(pairs.iter().map(|pair|pair.1 as i32).collect(),[pairs.len()],&device);
        let targets=KnownBinaryTargets {labels:vec![1.0,0.0,0.0,0.0,0.0,0.0],weights:vec![1.0;6]};
        let loss=model.loss(base.clone(),left,right,geometry.clone(),&targets);
        assert!(loss.to_data().try_to_vec_as::<f32>().unwrap()[0].is_finite());
        let gradients=loss.backward();
        let finite=|tensor:Option<Tensor<2>>|tensor.expect("gradient").to_data().try_to_vec_as::<f32>().unwrap().iter().all(|value|value.is_finite());
        assert!(finite(base.grad(&gradients)),"base gradient");
        assert!(finite(geometry.grad(&gradients)),"geometry gradient");
        assert!(finite(model.output.weight.val().grad(&gradients)),"head gradient");
        let output=host_gradient(model.output.weight.val().grad(&gradients).unwrap());
        assert!(output.iter().any(|value|value.abs()>1e-6),"fresh neutral detector must learn on its first update");
    }
    fn host_gradient(value:Tensor<2>)->Vec<f32>{value.to_data().try_to_vec_as::<f32>().unwrap()}
    #[test]
    fn fresh_duplicate_detector_starts_neutral_for_actual_tuple_contract_cpu() {
        let device=Device::ndarray();let model=DuplicateFactDetector::new(2,&device);
        let logits=model.forward(tensor(vec![0.2;16],[2,8],&device),
            crate::plan::int(vec![0],[1],&device),crate::plan::int(vec![1],[1],&device),
            tensor(vec![0.4,0.6,0.1,0.2,1.0],[1,5],&device));
        assert_eq!(logits.to_data().try_to_vec_as::<f32>().unwrap(),vec![0.0]);
    }
    #[test]
    #[ignore="Controlled GPU duplicate-cache comparison; requires DRE_TEST_GPU=1"]
    fn terminal_duplicate_cached_unaries_match_direct_pair_scores_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device();device.seed(412);
        let mut model=DuplicateFactDetector::new(4,&device);
        model.output.weight=burn::module::Param::from_tensor(Tensor::full([DUPLICATE_PAIR_WIDTH,1],0.03,&device));
        let base=tensor((0..7*16).map(|i|(i as f32-30.0)/101.0).collect(),[7,16],&device);
        let left=crate::plan::int(vec![0,1,2,3,4,5],[6],&device);
        let right=crate::plan::int(vec![6,5,4,3,2,1],[6],&device);
        let geometry=tensor((0..30).map(|i|(i%7) as f32/7.0).collect(),[6,5],&device);
        let direct=model.forward(base.clone(),left.clone(),right.clone(),geometry.clone()).to_data().try_to_vec_as::<f32>().unwrap();
        let encoded=model.prepare(base);
        let cached=model.forward_prepared(encoded.clone(),left.clone(),right.clone(),geometry.clone()).to_data().try_to_vec_as::<f32>().unwrap();
        let reversed=model.forward_prepared(encoded,right,left,geometry).to_data().try_to_vec_as::<f32>().unwrap();
        for ((direct,cached),reversed) in direct.iter().zip(&cached).zip(&reversed){
            assert!((direct-cached).abs()<=2e-5*(1.0+direct.abs()),"{direct} versus {cached}");
            assert_eq!(cached,reversed,"cached pair scores remain exactly swap symmetric");
        }
    }
    #[test]
    #[ignore="Controlled GPU semantic duplicate gradients; requires DRE_TEST_GPU=1"]
    fn duplicate_semantic_expectations_accept_dynamic_inventories_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();
        let mut model=DuplicateFactDetector::new(2,&device);
        model.output.weight=burn::module::Param::from_tensor(Tensor::full([DUPLICATE_PAIR_WIDTH,1],0.03,&device));
        for count in [3,5] {
            let relations=tensor((0..count*2).map(|i|((i*3%11) as f32-4.0)/9.0).collect(),[count,2],&device).require_grad();
            let probabilities=burn::tensor::activation::softmax(
                tensor((0..2*count).map(|i|(i as f32-2.0)/7.0).collect(),[2,count],&device),1).require_grad();
            let permutation=crate::plan::int((0..count).rev().map(|i|i as i32).collect(),[count],&device);
            let source=tensor((0..12).map(|i|(i as f32-3.0)/11.0).collect(),[2,6],&device);
            let base=Tensor::cat(vec![source.clone(),probabilities.clone().matmul(relations.clone())],1);
            let permuted=Tensor::cat(vec![source,probabilities.clone().select(1,permutation.clone())
                .matmul(relations.clone().select(0,permutation))],1);
            let left=crate::plan::int(vec![0],[1],&device);let right=crate::plan::int(vec![1],[1],&device);
            let geometry=tensor(vec![0.4,0.6,0.1,0.2,1.0],[1,5],&device);
            let logits=model.forward(base,left.clone(),right.clone(),geometry.clone());
            let expected=model.forward(permuted,left,right,geometry);
            let a=logits.clone().inner().to_data().try_to_vec_as::<f32>().unwrap()[0];
            let b=expected.inner().to_data().try_to_vec_as::<f32>().unwrap()[0];
            assert!((a-b).abs()<=2e-5*(1.0+b.abs()));
            let gradients=logits.sum().backward();
            for gradient in [relations.grad(&gradients),probabilities.grad(&gradients),model.unary.weight.val().grad(&gradients)] {
                let values=gradient.expect("semantic duplicate gradient").to_data().try_to_vec_as::<f32>().unwrap();
                assert!(values.iter().all(|value|value.is_finite()));
                assert!(values.iter().any(|value|value.abs()>1e-10));
            }
        }
    }
}
