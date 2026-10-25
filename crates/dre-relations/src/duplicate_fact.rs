//! Learned symmetric links between source-grounded facts, followed by transitive grouping.
use burn::nn::{Linear,LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::sigmoid;
use std::collections::BTreeMap;
use crate::learned_output::{KnownBinaryTargets,LearnedOutputDropout,LearnedOutputMlp,LEARNED_OUTPUT_CHUNK,LEARNED_OUTPUT_WIDTH,binary_output_logits,output_row_logits_with_dropout,connected_components,symmetric_features};

pub const DUPLICATE_GEOMETRY_FEATURES:usize=5;
pub fn duplicate_fact_feature_width(hidden:usize,relations:usize)->usize {3*(3*hidden+relations)+DUPLICATE_GEOMETRY_FEATURES}

#[derive(Config,Debug)]
pub struct DuplicateFactDetectorConfig {pub hidden:usize,pub relations:usize}
impl DuplicateFactDetectorConfig {pub fn init(&self,device:&Device)->DuplicateFactDetector {DuplicateFactDetector::new(self.hidden,self.relations,device)}}
#[derive(Module,Debug)]
pub struct DuplicateFactDetector {pub mlp:LearnedOutputMlp,pub output:Linear,hidden:usize,relations:usize}
impl DuplicateFactDetector {
    pub fn new(hidden:usize,relations:usize,device:&Device)->Self {
        assert!(hidden>0&&relations>1);
        Self {mlp:LearnedOutputMlp::new(duplicate_fact_feature_width(hidden,relations),device),
            output:LinearConfig::new(LEARNED_OUTPUT_WIDTH,1).init(device),hidden,relations}
    }
    /// Base rows are actual query hidden, pooled subject, pooled object and all native relation probabilities.
    /// Pair rows span the whole physical mode; execution tiles do not change the pair set.
    pub fn forward(&self,base:Tensor<2>,left:Tensor<1,Int>,right:Tensor<1,Int>,geometry:Tensor<2>)->Tensor<1> {
        self.forward_impl(base,left,right,geometry,None)
    }
    /// Retained-round pair rows with their original dropout masks, including old bucket padding draws.
    pub fn forward_with_dropout(&self,base:Tensor<2>,left:Tensor<1,Int>,right:Tensor<1,Int>,geometry:Tensor<2>,
        draw:&LearnedOutputDropout)->Tensor<1> {
        self.forward_impl(base,left,right,geometry,Some(draw))
    }
    fn forward_impl(&self,base:Tensor<2>,left:Tensor<1,Int>,right:Tensor<1,Int>,geometry:Tensor<2>,
        draw:Option<&LearnedOutputDropout>)->Tensor<1> {
        let pairs=left.dims()[0];assert_eq!(right.dims(),[pairs]);assert_eq!(geometry.dims(),[pairs,DUPLICATE_GEOMETRY_FEATURES]);
        assert_eq!(base.dims()[1],3*self.hidden+self.relations);
        if pairs==0 {return Tensor::zeros([0],&base.device());}
        debug_assert!(base.dims()[0]>0&&base.dims()[0]<=i32::MAX as usize,"duplicate endpoint target rows outside index representation");
        let mut outputs=Vec::with_capacity(pairs.div_ceil(LEARNED_OUTPUT_CHUNK));
        for first in (0..pairs).step_by(LEARNED_OUTPUT_CHUNK) {
            let end=(first+LEARNED_OUTPUT_CHUNK).min(pairs);
            debug_assert!(first<end&&end<=pairs&&end-first<=LEARNED_OUTPUT_CHUNK,"duplicate tail slice outside pair rows");
            let a=base.clone().select(0,left.clone().slice([first..end]));
            let b=base.clone().select(0,right.clone().slice([first..end]));
            let input=Tensor::cat(vec![symmetric_features(a,b),geometry.clone().slice([first..end])],1);
            outputs.push(match draw {
                Some(draw)=>output_row_logits_with_dropout(&self.mlp,&self.output,input,&draw.slice(first,end)).reshape([end-first]),
                None=>binary_output_logits(&self.mlp,&self.output,input),
            });
        }
        if outputs.len()==1 {outputs.pop().unwrap()}else{Tensor::cat(outputs,0)}
    }
    pub fn probabilities(&self,base:Tensor<2>,left:Tensor<1,Int>,right:Tensor<1,Int>,geometry:Tensor<2>)->Tensor<1> {
        sigmoid(self.forward(base,left,right,geometry))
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

#[derive(Debug,Clone,PartialEq,Eq)]
pub struct DuplicateGroups {pub representative_for:Vec<usize>,pub representatives:Vec<usize>}
/// A sigmoid probability of at least one half creates a link. Components keep the highest fact score.
pub fn duplicate_groups(facts:&[FactLocation],fact_probabilities:&[f32],pairs:&[(usize,usize)],link_probabilities:&[f32])->DuplicateGroups {
    assert_eq!(facts.len(),fact_probabilities.len());assert_eq!(pairs.len(),link_probabilities.len());
    assert!(fact_probabilities.iter().all(|&value|value.is_finite()&&(0.0..=1.0).contains(&value)));
    for (&(left,right),&probability) in pairs.iter().zip(link_probabilities) {
        assert!(left<facts.len()&&right<facts.len()&&left!=right);assert_eq!(facts[left].document,facts[right].document);
        assert!(probability.is_finite()&&(0.0..=1.0).contains(&probability));
    }
    let components=connected_components(facts.len(),pairs.iter().zip(link_probabilities).filter_map(|(&pair,&probability)|(probability>=0.5).then_some(pair)));
    let mut best=vec![None;facts.len()];
    for (index,&component) in components.iter().enumerate() {
        let replace=best[component].is_none_or(|previous:usize|fact_probabilities[index]>fact_probabilities[previous]
            ||(fact_probabilities[index]==fact_probabilities[previous]&&(facts[index].source_index,index)<(facts[previous].source_index,previous)));
        if replace {best[component]=Some(index);}
    }
    let representative_for=components.into_iter().map(|component|best[component].unwrap()).collect::<Vec<_>>();
    let mut representatives=best.into_iter().flatten().collect::<Vec<_>>();representatives.sort_by_key(|&index|(facts[index].source_index,index));
    DuplicateGroups {representative_for,representatives}
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tensor(values:Vec<f32>,shape:[usize;2],device:&Device)->Tensor<2> {Tensor::from_data(TensorData::new(values,shape),device)}
    #[test]
    fn exp004_duplicate_features_and_inference_are_symmetric_cpu() {
        let device=Device::ndarray();let model=DuplicateFactDetector::new(2,3,&device);
        let base=tensor((0..18).map(|index|(index as f32-7.0)/11.0).collect(),[2,9],&device);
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
        let device=Device::ndarray().autodiff();let model=DuplicateFactDetector::new(2,3,&device);
        let mut values=(0..27).map(|index|(index as f32-8.0)/17.0).collect::<Vec<_>>();values[18..].fill(f32::NAN);
        let base=tensor(values,[3,9],&device).require_grad();let geometry=tensor(vec![0.4,0.6,0.1,0.2,1.0,f32::NAN,f32::NAN,f32::NAN,f32::NAN,f32::NAN],[2,5],&device).require_grad();
        let loss=model.loss(base.clone(),crate::plan::int(vec![0,0],[2],&device),crate::plan::int(vec![1,2],[2],&device),geometry.clone(),
            &KnownBinaryTargets {labels:vec![1.0,f32::NAN],weights:vec![1.0,0.0]});
        assert!(loss.to_data().try_to_vec_as::<f32>().unwrap()[0].is_finite());let gradients=loss.backward();
        assert!(base.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()[18..].iter().all(|&value|value==0.0));
        assert!(geometry.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()[5..].iter().all(|&value|value==0.0));
    }
    #[test]
    fn exp004_duplicate_components_choose_highest_score_then_source_index() {
        let facts=(0..4).map(|index|FactLocation {document:usize::from(index==3),subject:(0,1),object:(2,3),relation:1,document_bytes:3,
            source_index:[17,4,9,2][index]}).collect::<Vec<_>>();
        let result=duplicate_groups(&facts,&[0.8,0.9,0.9,0.7],&[(0,1),(1,2),(0,2)],&[0.5,0.8,0.1]);
        assert_eq!(result.representative_for,vec![1,1,1,3]);assert_eq!(result.representatives,vec![3,1]);
        assert_eq!(within_document_fact_pairs(&facts),vec![(0,1),(0,2),(1,2)]);
        let forward=duplicate_geometry(&facts,&[(0,1)],&Device::ndarray()).to_data();
        let reverse=duplicate_geometry(&facts,&[(1,0)],&Device::ndarray()).to_data();assert_eq!(forward,reverse);
    }
    #[test]
    fn exp004_duplicate_all_unknown_keeps_parameters_out_of_optimizer_updates() {
        let device=Device::ndarray().autodiff();let model=DuplicateFactDetector::new(2,3,&device);
        let base=tensor(vec![f32::NAN;18],[2,9],&device).require_grad();
        let geometry=tensor(vec![f32::NAN;5],[1,5],&device).require_grad();
        let loss=model.loss(base.clone(),crate::plan::int(vec![0],[1],&device),crate::plan::int(vec![1],[1],&device),geometry.clone(),
            &KnownBinaryTargets {labels:vec![f32::NAN],weights:vec![0.0]});
        assert_eq!(loss.to_data().try_to_vec_as::<f32>().unwrap(),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();let gradients=(loss+anchor.sum()).backward();
        assert!(base.grad(&gradients).is_none()&&geometry.grad(&gradients).is_none());
        assert!(model.output.weight.val().grad(&gradients).is_none()&&model.mlp.first.weight.val().grad(&gradients).is_none());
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

        // Identical base rows (|a−b| = 0) and one-hot relation probabilities still give finite loss and gradients.
        let model=DuplicateFactDetector::new(2,3,&device);
        let row=|seed:f32|vec![seed,-seed,0.5*seed,0.25,-0.75,seed*seed,1.0,0.0,0.0];
        let base=tensor([row(0.3),row(0.3),row(-1.2),row(0.0)].concat(),[4,9],&device).require_grad();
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
    }
}
