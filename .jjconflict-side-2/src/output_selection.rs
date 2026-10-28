//! Extraction-specific admission and grounding utility over model-produced assertions.
//! Cached neural rows drive CPU group actions; visited source-known decisions train in chunks.
use std::collections::BTreeMap;
use burn::{nn::{Linear,LinearConfig},prelude::*};
use dre_relations::{duplicate_fact::{DuplicateFactDetector,FactLocation},fact_output::FactOutputFeatures,
    learned_output::{KnownBinaryTargets,LEARNED_OUTPUT_WIDTH,LEARNED_OUTPUT_CHUNK,symmetric_features}};

pub const GROUP_FEATURES:usize=15;
pub const SELECTION_EMBEDDING:usize=32;
pub const ADMISSION_FEATURES:usize=3*SELECTION_EMBEDDING+GROUP_FEATURES;
pub const ADMISSION_OUTPUTS:usize=5;
pub const REPRESENTATIVE_FEATURES:usize=24;
/// The complete v6 prefix includes its historical max-posterior summary in the last
/// scalar column. Retain it for exact imports; it does not identify the selected label.
pub fn representative_v6_feature_width(hidden:usize,relations:usize)->usize {3*hidden+relations+REPRESENTATIVE_FEATURES}
/// Append the selected native-label onehot [R], then the selected posterior [1].
pub fn representative_feature_width(hidden:usize,relations:usize)->usize {representative_v6_feature_width(hidden,relations)+relations+1}
/// Expand weight or optimizer-moment input axis 0 without changing the v6 prefix.
pub fn expand_representative_v6_input(value:Tensor<2>,hidden:usize,relations:usize)->Tensor<2> {
    let [inputs,outputs]=value.dims();assert_eq!(inputs,representative_v6_feature_width(hidden,relations));
    let zeros=Tensor::zeros([relations+1,outputs],(&value.device(),value.dtype()));
    Tensor::cat(vec![value,zeros],0)
}
#[derive(Module,Debug)]
pub struct OutputSelection {pub projection:Linear,pub admission:Linear,pub representative:Linear}
impl OutputSelection {
    pub fn new(hidden:usize,relations:usize,device:&Device)->Self {
        let mut representative=LinearConfig::new(representative_v6_feature_width(hidden,relations),1).init(device);
        representative.weight=representative.weight.map(|value|{
            let trainable=value.is_require_grad();
            expand_representative_v6_input(value,hidden,relations).detach().set_require_grad(trainable)
        });
        Self {projection:LinearConfig::new(LEARNED_OUTPUT_WIDTH,SELECTION_EMBEDDING-1).init(device),
            admission:LinearConfig::new(ADMISSION_FEATURES,ADMISSION_OUTPUTS).init(device),
            representative}
    }
    fn embeddings(&self,duplicate:&DuplicateFactDetector,base:Tensor<2>)->Tensor<2>{
        let source=duplicate.unary_representation(base);
        Tensor::cat(vec![self.projection.forward(source.clone()),duplicate.output.forward(source)],1)
    }
    fn admission_logits(&self,candidate:Tensor<2>,summary:Tensor<2>,features:Tensor<2>)->Tensor<2>{
        self.admission.forward(Tensor::cat(vec![symmetric_features(candidate,summary),features],1))
    }
}

/// Exact source matches label losses only; missing/unrated assertions remain unknown.
#[derive(Clone,Copy,Debug,Default)]
pub struct SourceTarget {pub subject:Option<usize>,pub object:Option<usize>,pub valid:Option<bool>}
#[derive(Default)]
pub struct SelectionLossRows {pub logits:Vec<Tensor<1>>,pub targets:KnownBinaryTargets,pub owners:Vec<(usize,usize)>}
pub struct SelectionResult {
    pub representative_for:Vec<Option<usize>>,pub representatives:Vec<usize>,
    /// Candidate/group decisions, not a transitive pair graph.
    pub admissions:Vec<(usize,usize,f32)>,pub comparisons:usize,pub loss:SelectionLossRows,
}
pub struct SelectionInputs<'a> {
    pub base:&'a Tensor<2>,pub fact:&'a FactOutputFeatures,pub locations:&'a [Option<FactLocation>],
    pub entity_ids:&'a [[Option<usize>;2]],pub probabilities:&'a [f32],pub eligible:&'a [bool],pub accepted:&'a [bool],
}
struct Group {
    members:Vec<usize>,sum:[f32;SELECTION_EMBEDDING],document_bytes:usize,
    boundary_sum:[f64;4],minimum:[usize;4],maximum:[usize;4],
    ids:[BTreeMap<usize,usize>;2],fact_sum:f64,fact_min:f32,
    source:Option<SourceTarget>,source_same:[bool;2],source_known:[bool;2],
}
impl Group {
    fn new(index:usize,embedding:&[f32],location:FactLocation,ids:[Option<usize>;2],probability:f32,source:Option<SourceTarget>)->Self {
        let boundaries=[location.subject.0,location.subject.1,location.object.0,location.object.1];
        Self {members:vec![index],sum:embedding.try_into().expect("selection embedding width"),document_bytes:location.document_bytes,
            boundary_sum:boundaries.map(|value|value as f64),minimum:boundaries,maximum:boundaries,
            ids:ids.map(|id|id.map(|id|BTreeMap::from([(id,1)])).unwrap_or_default()),fact_sum:f64::from(probability),fact_min:probability,
            source,source_same:[true;2],source_known:source.map(|source|[source.subject.is_some(),source.object.is_some()]).unwrap_or([false;2])}
    }
    fn add(&mut self,index:usize,embedding:&[f32],location:FactLocation,ids:[Option<usize>;2],probability:f32,source:Option<SourceTarget>) {
        self.members.push(index);for (sum,&value) in self.sum.iter_mut().zip(embedding){*sum+=value;}
        for (field,value) in [location.subject.0,location.subject.1,location.object.0,location.object.1].into_iter().enumerate() {
            self.boundary_sum[field]+=value as f64;self.minimum[field]=self.minimum[field].min(value);self.maximum[field]=self.maximum[field].max(value);
        }
        for (role,id) in ids.into_iter().enumerate() {if let Some(id)=id {*self.ids[role].entry(id).or_default()+=1;}}
        self.fact_sum+=f64::from(probability);self.fact_min=self.fact_min.min(probability);
        if let (Some(first),Some(next))=(self.source,source) {
            self.source_same[0]&=first.subject.is_some()&&first.subject==next.subject;
            self.source_same[1]&=first.object.is_some()&&first.object==next.object;
            self.source_known[0]&=next.subject.is_some();self.source_known[1]&=next.object.is_some();
            if next.valid.is_none() {self.source.as_mut().unwrap().valid=None;}
        }else{self.source=None;self.source_known=[false;2];}
    }
    fn labels(&self,candidate:SourceTarget)->[Option<bool>;4] {
        let Some(source)=self.source else{return [None;4];};
        let equal=|left:Option<usize>,right:Option<usize>,same:bool,known:bool|if known{left.zip(right).map(|(left,right)|same&&left==right)}else{None};
        let subject=equal(source.subject,candidate.subject,self.source_same[0],self.source_known[0]);
        let object=equal(source.object,candidate.object,self.source_same[1],self.source_known[1]);
        let assertion=source.valid.zip(candidate.valid).and_then(|_|subject.zip(object).map(|(subject,object)|subject&&object));
        [assertion,subject,object,assertion]
    }
    fn features(&self,location:FactLocation,ids:[Option<usize>;2],probability:f32)->[f32;GROUP_FEATURES] {
        let count=self.members.len() as f64;let bytes=self.document_bytes as f64;let mean=self.boundary_sum.map(|value|value/count);
        let overlap=|start:usize,end:usize,lo:f64,hi:f64| {
            let intersection=((end as f64).min(hi)-(start as f64).max(lo)).max(0.0);
            (intersection/((end-start) as f64+hi-lo-intersection).max(f64::MIN_POSITIVE)) as f32
        };
        let si=overlap(location.subject.0,location.subject.1,mean[0],mean[1]);let oi=overlap(location.object.0,location.object.1,mean[2],mean[3]);
        let sd=(((location.subject.0 as f64-mean[0]).abs()+(location.subject.1 as f64-mean[1]).abs())/(2.0*bytes)) as f32;
        let od=(((location.object.0 as f64-mean[2]).abs()+(location.object.1 as f64-mean[3]).abs())/(2.0*bytes)) as f32;
        let agreement=|role:usize|ids[role].and_then(|id|self.ids[role].get(&id)).copied().unwrap_or(0) as f32/count as f32;
        [(count as f32).ln_1p(),agreement(0),agreement(1),agreement(0)*agreement(1),si,oi,
            overlap(location.subject.0,location.subject.1,self.minimum[0] as f64,self.maximum[1] as f64),
            overlap(location.object.0,location.object.1,self.minimum[2] as f64,self.maximum[3] as f64),sd,od,
            ((self.maximum[1]-self.minimum[0]) as f64/bytes) as f32,((self.maximum[3]-self.minimum[2]) as f64/bytes) as f32,
            (self.fact_sum/count) as f32,self.fact_min,probability]
    }
    fn mean(&self)->[f32;SELECTION_EMBEDDING]{let count=self.members.len() as f32;self.sum.map(|value|value/count)}
}

/// One small learned matrix is read once, not once per candidate. Its feature order and
/// five outputs are exactly the differentiable `admission_logits` function above.
struct HostAdmission {weights:Vec<f32>,bias:[f32;ADMISSION_OUTPUTS]}
impl HostAdmission {
    fn new(layer:&Linear)->Result<Self,String>{
        let device=layer.weight.val().device();
        let bias=layer.bias.as_ref().map(|bias|bias.val().unsqueeze_dim(0)).unwrap_or_else(||Tensor::zeros([1,ADMISSION_OUTPUTS],&device));
        let mut values=Tensor::cat(vec![layer.weight.val(),bias],0).inner().to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string())?;
        if values.iter().any(|value|!value.is_finite()){return Err("non-finite output admission parameters".into());}
        let bias=values.split_off(ADMISSION_FEATURES*ADMISSION_OUTPUTS).try_into().expect("admission bias width");
        Ok(Self{weights:values,bias})
    }
    fn score<const N:usize>(&self,candidate:&[f32],summary:&[f32;SELECTION_EMBEDDING],features:&[f32;GROUP_FEATURES],columns:[usize;N])->[f32;N]{
        let mut input=[0.0;ADMISSION_FEATURES];
        for column in 0..SELECTION_EMBEDDING{
            input[column]=candidate[column]+summary[column];input[SELECTION_EMBEDDING+column]=(candidate[column]-summary[column]).abs();
            input[2*SELECTION_EMBEDDING+column]=candidate[column]*summary[column];
        }
        input[3*SELECTION_EMBEDDING..].copy_from_slice(features);let mut logits=[0.0;N];
        for (feature,&value) in input.iter().enumerate(){for (logit,&column) in logits.iter_mut().zip(&columns){*logit+=value*self.weights[feature*ADMISSION_OUTPUTS+column];}}
        for (logit,column) in logits.iter_mut().zip(columns){*logit+=self.bias[column];}
        logits
    }
}
struct Comparison {candidate:usize,group:usize,prefix:usize,features:[f32;GROUP_FEATURES],labels:[Option<bool>;4],document:usize}
fn tensor(values:Vec<f32>,rows:usize,width:usize,device:&Device)->Tensor<2> {Tensor::from_data(TensorData::new(values,[rows,width]),device)}
fn indices(values:impl IntoIterator<Item=usize>,device:&Device)->Tensor<1,Int>{
    let values=values.into_iter().map(|value|i32::try_from(value).expect("selection row index")).collect::<Vec<_>>();let rows=values.len();
    Tensor::from_data(TensorData::new(values,[rows]),device)
}
fn utility_input(inputs:&SelectionInputs<'_>,indices:Tensor<1,Int>,probabilities:Vec<f32>)->Tensor<2> {
    let fact=inputs.fact.select(indices.clone());let rows=probabilities.len();let device=inputs.base.device();
    let legacy_max_posterior=fact.relation_probabilities.clone().max_dim(1);
    let scalar=Tensor::cat(vec![tensor(probabilities,rows,1,&device),fact.span_probabilities,fact.none_probabilities,
        fact.byte_probabilities,fact.entropies,fact.geometry,legacy_max_posterior,
        fact.selected_relation,fact.selected_relation_probability],1);
    let scalar=if device.is_autodiff(){scalar.inner().autodiff()}else{scalar};
    Tensor::cat(vec![inputs.base.clone().select(0,indices),scalar],1)
}

/// Every visited group is a prefix of its final, append-only member list. One segmented
/// prefix computation therefore provides all differentiable means with O(candidates*32)
/// storage, rather than duplicating a hidden-width group tensor for each comparison.
fn group_prefixes(embeddings:Tensor<2>,groups:&[Group],host:&[f32])->(Tensor<2>,Vec<usize>){
    let device=embeddings.device();let mut rows=Vec::new();let mut starts=Vec::new();let mut counts=Vec::new();let mut offsets=Vec::with_capacity(groups.len());let mut forward=Vec::new();
    for group in groups{
        let start=rows.len();offsets.push(start);let mut sum=[0.0;SELECTION_EMBEDDING];
        for (prefix,&member) in group.members.iter().enumerate(){
            rows.push(member);starts.push(start);counts.push((prefix+1) as f32);
            for (column,value) in sum.iter_mut().enumerate(){*value+=host[member*(SELECTION_EMBEDDING+1)+column+1];}
            forward.extend(sum.map(|value|value/(prefix+1) as f32));
        }
    }
    let count=rows.len();let cumulative=embeddings.select(0,indices(rows,&device)).cumsum(0);
    let baseline=Tensor::cat(vec![Tensor::zeros([1,SELECTION_EMBEDDING],&device),cumulative.clone()],0).select(0,indices(starts,&device));
    let means=(cumulative-baseline)/tensor(counts,count,1,&device);
    // The cached CPU f32 additions define the rollout's forward values. Retain those exact
    // values, with the analytic member-mean derivative from the batched prefix calculation.
    // This is numerical cache reuse, not a gradient through the discrete admission action.
    let detached=if device.is_autodiff(){means.clone().inner().autodiff()}else{means.clone()};
    (tensor(forward,count,SELECTION_EMBEDDING,&device)+(means-detached),offsets)
}
fn comparison_losses(policy:&OutputSelection,embeddings:Tensor<2>,groups:&[Group],host:&[f32],visited:&[Comparison],loss:&mut SelectionLossRows){
    if visited.is_empty(){return;}
    let device=embeddings.device();let (prefixes,offsets)=group_prefixes(embeddings.clone(),groups,host);
    for chunk in visited.chunks(LEARNED_OUTPUT_CHUNK){
        let candidate=embeddings.clone().select(0,indices(chunk.iter().map(|row|row.candidate),&device));
        let summary=prefixes.clone().select(0,indices(chunk.iter().map(|row|offsets[row.group]+row.prefix-1),&device));
        let features=tensor(chunk.iter().flat_map(|row|row.features).collect(),chunk.len(),GROUP_FEATURES,&device);
        let logits=policy.admission_logits(candidate,summary,features);
        let logits=Tensor::cat(vec![logits.clone().slice([0..chunk.len(),0..3]),
            logits.clone().slice([0..chunk.len(),3..4])-logits.slice([0..chunk.len(),4..5])],1).reshape([chunk.len()*4]);
        let mut known=Vec::new();
        for (row,comparison) in chunk.iter().enumerate(){for (column,target) in comparison.labels.into_iter().enumerate(){if let Some(target)=target{
            known.push(row*4+column);loss.targets.labels.push(f32::from(target));loss.targets.weights.push(1.0);loss.owners.push((comparison.document,0));
        }}}
        loss.logits.push(logits.select(0,indices(known,&device)));
    }
}

/// Stable sequential admission runs entirely over cached host rows. Gold/source identities
/// observe losses after each action; they never choose candidates, groups or representatives.
/// Relations are exact legal native identities, and different predicted entity IDs are evidence
/// rather than an eligibility rule. Groups append members but never merge into other groups.
pub fn select_outputs(policy:&OutputSelection,duplicate:&DuplicateFactDetector,inputs:SelectionInputs<'_>,source:Option<&[SourceTarget]>)->Result<SelectionResult,String> {
    let n=inputs.locations.len();assert_eq!(inputs.base.dims()[0],n);assert_eq!(inputs.entity_ids.len(),n);
    assert_eq!(inputs.probabilities.len(),n);assert_eq!(inputs.eligible.len(),n);assert_eq!(inputs.accepted.len(),n);if let Some(source)=source{assert_eq!(source.len(),n);}
    let mut order=(0..n).filter(|&index|inputs.eligible[index]&&inputs.locations[index].is_some()).collect::<Vec<_>>();
    order.sort_by_key(|&index|{let fact=inputs.locations[index].unwrap();(fact.document,fact.relation,fact.subject,fact.object,fact.source_index)});
    let mut result=SelectionResult{representative_for:vec![None;n],representatives:Vec::new(),admissions:Vec::new(),comparisons:0,loss:SelectionLossRows::default()};
    if order.is_empty(){return Ok(result);}
    let device=inputs.base.device();let selected=indices(order.iter().copied(),&device);
    let embeddings=policy.embeddings(duplicate,inputs.base.clone().select(0,selected.clone()));
    let utility=policy.representative.forward(utility_input(&inputs,selected,order.iter().map(|&index|inputs.probabilities[index]).collect())).reshape([order.len()]);
    let host=Tensor::cat(vec![utility.clone().unsqueeze_dim(1),embeddings.clone()],1).inner().to_data().try_to_vec_as::<f32>().map_err(|error|error.to_string())?;
    if host.iter().any(|value|!value.is_finite()){return Err("non-finite cached output selection features".into());}
    let scorer=HostAdmission::new(&policy.admission)?;
    if let Some(source)=source{
        let mut known=Vec::new();for (local,&index) in order.iter().enumerate(){if let Some(valid)=source[index].valid{
            known.push(local);result.loss.targets.labels.push(f32::from(valid));result.loss.targets.weights.push(1.0);result.loss.owners.push((inputs.locations[index].unwrap().document,0));
        }}
        if !known.is_empty(){result.loss.logits.push(utility.select(0,indices(known,&device)));}
    }
    let mut groups=Vec::<Group>::new();let mut group_indices=BTreeMap::<(usize,usize),Vec<usize>>::new();let mut visited=Vec::new();
    // No tensor operations, parameter reads or device synchronization occur in this loop.
    for (local,&index) in order.iter().enumerate(){
        if !inputs.accepted[index]{continue;}
        let location=inputs.locations[index].unwrap();let key=(location.document,location.relation);
        let embedding=&host[local*(SELECTION_EMBEDDING+1)+1..(local+1)*(SELECTION_EMBEDDING+1)];
        let mut chosen=None;let mut best=0.0f32;
        for &group_index in group_indices.get(&key).map(Vec::as_slice).unwrap_or(&[]){
            let group=&groups[group_index];let features=group.features(location,inputs.entity_ids[index],inputs.probabilities[index]);
            let logits=scorer.score(embedding,&group.mean(),&features,[3,4]);
            if logits.iter().any(|value|!value.is_finite()){return Err("non-finite output group admission".into());}
            let advantage=logits[0]-logits[1];result.comparisons+=1;if advantage>best{best=advantage;chosen=Some(group_index);}
            if let Some(source)=source{let labels=group.labels(source[index]);if labels.iter().any(Option::is_some){
                visited.push(Comparison{candidate:local,group:group_index,prefix:group.members.len(),features,labels,document:location.document});
            }}
        }
        if let Some(group)=chosen{
            result.admissions.push((index,order[groups[group].members[0]],1.0/(1.0+(-best).exp())));
            groups[group].add(local,embedding,location,inputs.entity_ids[index],inputs.probabilities[index],source.map(|source|source[index]));
        }else{
            let group=groups.len();groups.push(Group::new(local,embedding,location,inputs.entity_ids[index],inputs.probabilities[index],source.map(|source|source[index])));
            group_indices.entry(key).or_default().push(group);
        }
    }
    comparison_losses(policy,embeddings,&groups,&host,&visited,&mut result.loss);
    for group in groups{
        let mut best=group.members[0];for &member in &group.members[1..]{if host[member*(SELECTION_EMBEDDING+1)]>host[best*(SELECTION_EMBEDDING+1)]{best=member;}}
        for member in group.members{result.representative_for[order[member]]=Some(order[best]);}result.representatives.push(order[best]);
    }
    result.representatives.sort_by_key(|&index|{let fact=inputs.locations[index].unwrap();(fact.document,fact.source_index)});
    Ok(result)
}

#[cfg(test)]
#[path="output_selection_tests.rs"]
mod tests;
