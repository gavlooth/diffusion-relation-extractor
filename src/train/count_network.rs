//! H049 count network κ_θ(C | z, s): the count node's per-root law (design §23).
//!
//! A small MLP reads the detached mean encoder output, the token count and a detached
//! summary of the document's count state, and gives every document root z a negative
//! binomial NB(μ_z, α_z) truncated to 0..=Q. These are the only count-specific parameters.
//! They live on the host in f64 with their own Adam and receive gradient only from
//! analytically marginalised observed events, -log P(B | s), through the count node's
//! responsibilities (`dre_relations::count_node::CountInputs::event_gradient`), and only on
//! documents whose count is observed (exhaustive sources); a sampled completion never enters
//! their gradient, and an update without such a document leaves them and their Adam state
//! unchanged. Initialisation: every root at H047's feature-free Re-DocRED law, hidden
//! contributions zero.
//!
//! The count evidence is not learned: log L_c(C) = log Z_c(C) exactly (H050). log Z_c(C) =
//! (a_j/σ_j²)·y_j(C) − log-sum-exp, and the forward density log q_j(c_j | C) differs from it
//! by a term that does not depend on C (every centred clean vector has the same norm), so
//! L_c is the likelihood of the count observation. This fixes that one factor; it does not
//! make the learned joint posterior calibrated. Format 1 networks carried a learned strength
//! τ; `convert_bundle current` drops it.
use dre_relations::count_field::{COUNT_PRIOR_FIT,CountLaw,nb_log_pmf_gradient};
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use std::path::Path;

pub const COUNT_NETWORK_FILE:&str="count_network.json";
pub const COUNT_NETWORK_FORMAT:&str="dre-count-network-2";
/// Format 1 appended a learned count evidence strength τ to the parameters (H049).
pub const COUNT_NETWORK_FORMAT_TAU:&str="dre-count-network-1";
pub const HIDDEN:usize=32;
/// Detached count-state summary width (`CountState::summary`).
pub const SUMMARY:usize=3;
/// Mean log token count of H047's Re-DocRED fitting documents; centres the token input only.
pub const LOG_TOKEN_CENTER:f64=5.649764588269023;
/// Optimizer settings are H047's guesses, not measured optima.
pub const LEARNING_RATE:f64=1e-3;
pub const WEIGHT_DECAY:f64=1e-4;
/// lgamma differences lose precision for 1/α beyond e^10; outside this range α is held.
const LOG_ALPHA_RANGE:(f64,f64)=(-10.0,5.0);
const BETA:(f64,f64)=(0.9,0.999);

/// Width of the count features: `RelationExtractor::encode` maps `h_final` to the denoiser width
/// through the residual head map, so the raw encoder width `embedding.d_model` is wrong (H047 2cdef55).
pub fn feature_width(config:&crate::RelationExtractorConfig)->usize {config.denoiser.hidden}

#[derive(Debug,Clone,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountNetwork {
    pub format:String,
    pub input_width:usize,
    pub hidden:usize,
    pub roots:usize,
    pub feature_mean:Vec<f64>,
    pub feature_scale:Vec<f64>,
    /// W1 `[hidden, width]`, b1 `[hidden]`, W_mu `[roots, hidden]`, W_alpha `[roots, hidden]`,
    /// a, b, c `[roots]` each (log μ_z = a_z + b_z log T + W_mu h, log α_z = c_z + W_alpha h).
    pub parameters:Vec<f64>,
    pub adam_first:Vec<f64>,
    pub adam_second:Vec<f64>,
    pub adam_steps:u64,
    pub updates:u64,
    pub documents:u64,
    pub provenance:Value,
}

/// One document's detached inputs at one call.
#[derive(Debug,Clone,Copy)]
pub struct CountInput<'a> {pub features:&'a [f32],pub tokens:usize,pub summary:[f64;SUMMARY]}

struct Forward {input:Vec<f64>,hidden:Vec<f64>,slope:Vec<f64>,log_mu:Vec<f64>,log_alpha:Vec<f64>}

fn silu(x:f64)->(f64,f64) {let s=1.0/(1.0+(-x).exp());(x*s,s*(1.0+x*(1.0-s)))}
fn splitmix(state:&mut u64)->u64 {
    *state=state.wrapping_add(0x9e37_79b9_7f4a_7c15);let mut z=*state;
    z=(z^(z>>30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);z=(z^(z>>27)).wrapping_mul(0x94d0_49bb_1331_11eb);z^(z>>31)
}
fn unit(state:&mut u64)->f64 {((splitmix(state)>>11) as f64+0.5)/(1u64<<53) as f64}

impl CountNetwork {
    pub fn initial(input_width:usize,roots:usize,seed:u64)->Self {
        let width=input_width+1+SUMMARY;let count=HIDDEN*width+HIDDEN+2*roots*HIDDEN+3*roots;
        let mut parameters=vec![0.0;count];let mut state=seed;let scale=(1.0/width as f64).sqrt();
        for weight in &mut parameters[..HIDDEN*width] {
            let (u,v)=(unit(&mut state),unit(&mut state));
            *weight=scale*(-2.0*u.ln()).sqrt()*(2.0*std::f64::consts::PI*v).cos();
        }
        let mut network=Self {format:COUNT_NETWORK_FORMAT.into(),input_width,hidden:HIDDEN,roots,
            feature_mean:vec![0.0;input_width],feature_scale:vec![1.0;input_width],parameters,
            adam_first:vec![0.0;count],adam_second:vec![0.0;count],adam_steps:0,updates:0,documents:0,
            provenance:json!({"initialization":"every root at H047's feature-free Re-DocRED NB fit, hidden contributions zero; count evidence is the exact count observation likelihood","seed":seed.to_string()})};
        let (a,b,c)=network.tail();
        for z in 0..roots {network.parameters[a+z]=COUNT_PRIOR_FIT[0];network.parameters[b+z]=COUNT_PRIOR_FIT[1];network.parameters[c+z]=COUNT_PRIOR_FIT[2];}
        network
    }
    fn width(&self)->usize {self.input_width+1+SUMMARY}
    fn parameter_count(&self)->usize {self.hidden*self.width()+self.hidden+2*self.roots*self.hidden+3*self.roots}
    /// Starts of b1, W_mu and W_alpha.
    fn offsets(&self)->(usize,usize,usize) {let b1=self.hidden*self.width();(b1,b1+self.hidden,b1+self.hidden+self.roots*self.hidden)}
    /// Starts of a, b and c.
    fn tail(&self)->(usize,usize,usize) {
        let a=self.offsets().2+self.roots*self.hidden;(a,a+self.roots,a+2*self.roots)
    }
    /// Format 1 (H049) to the current format: the learned count evidence strength τ, the last
    /// parameter, and its Adam moments are dropped; κ, its Adam state and counters are kept.
    /// Returns the dropped τ.
    pub fn migrate_learned_tau(mut self)->Result<(Self,f64),String> {
        if self.format!=COUNT_NETWORK_FORMAT_TAU {return Err(format!("count network format {} is not {COUNT_NETWORK_FORMAT_TAU}",self.format));}
        let count=self.parameter_count();
        if self.parameters.len()!=count+1||self.adam_first.len()!=count+1||self.adam_second.len()!=count+1 {
            return Err("format 1 count network parameter shapes differ from its declared widths".into());
        }
        let tau=self.parameters.pop().expect("checked length");self.adam_first.pop();self.adam_second.pop();
        self.format=COUNT_NETWORK_FORMAT.into();
        self.validate()?;Ok((self,tau))
    }
    pub fn validate(&self)->Result<(),String> {
        let count=self.parameter_count();
        if self.format!=COUNT_NETWORK_FORMAT {return Err(format!("count network format {} is not {COUNT_NETWORK_FORMAT}",self.format));}
        if self.roots==0||self.parameters.len()!=count||self.adam_first.len()!=count||self.adam_second.len()!=count
            ||self.feature_mean.len()!=self.input_width||self.feature_scale.len()!=self.input_width {
            return Err("count network parameter shapes differ from its declared widths".into());
        }
        if self.parameters.iter().chain(&self.feature_mean).chain(&self.feature_scale).any(|x|!x.is_finite())
            ||self.feature_scale.iter().any(|&x|x<=0.0) {return Err("count network holds nonfinite values".into());}
        Ok(())
    }
    pub fn load(bundle:&Path)->Result<Self,String> {
        let path=bundle.join(COUNT_NETWORK_FILE);
        let network:Self=serde_json::from_slice(&std::fs::read(&path).map_err(|error|format!("{}: {error}",path.display()))?)
            .map_err(|error|format!("{}: {error}",path.display()))?;
        network.validate()?;Ok(network)
    }
    pub fn write(&self,directory:&Path)->Result<(),String> {
        self.validate()?;let path=directory.join(COUNT_NETWORK_FILE);
        std::fs::write(&path,serde_json::to_vec(self).map_err(|error|error.to_string())?).map_err(|error|format!("{}: {error}",path.display()))
    }
    fn forward(&self,input:&CountInput<'_>)->Result<Forward,String> {
        if input.features.len()!=self.input_width {return Err(format!("count network expects {} features, got {}",self.input_width,input.features.len()));}
        if input.tokens==0 {return Err("count network needs a nonempty document".into());}
        let log_tokens=(input.tokens as f64).ln();
        let mut x=input.features.iter().zip(&self.feature_mean).zip(&self.feature_scale)
            .map(|((&v,&mean),&scale)|(f64::from(v)-mean)/scale).collect::<Vec<_>>();
        x.push(log_tokens-LOG_TOKEN_CENTER);x.extend_from_slice(&input.summary);
        if x.iter().any(|v|!v.is_finite()) {return Err("count network input is nonfinite".into());}
        let (b1,w_mu,w_alpha)=self.offsets();let (a,b,c)=self.tail();let width=self.width();let p=&self.parameters;
        let mut hidden=vec![0.0;self.hidden];let mut slope=vec![0.0;self.hidden];
        for j in 0..self.hidden {
            let pre=p[b1+j]+(0..width).map(|i|p[j*width+i]*x[i]).sum::<f64>();
            (hidden[j],slope[j])=silu(pre);
        }
        let dot=|start:usize,z:usize|(0..self.hidden).map(|j|p[start+z*self.hidden+j]*hidden[j]).sum::<f64>();
        let log_mu=(0..self.roots).map(|z|p[a+z]+p[b+z]*log_tokens+dot(w_mu,z)).collect();
        let log_alpha=(0..self.roots).map(|z|p[c+z]+dot(w_alpha,z)).collect();
        Ok(Forward {input:x,hidden,slope,log_mu,log_alpha})
    }
    fn alpha(log_alpha:f64)->f64 {log_alpha.clamp(LOG_ALPHA_RANGE.0,LOG_ALPHA_RANGE.1).exp()}
    /// log κ_z(C) for C in 0..=capacity, `[roots][capacity + 1]`.
    pub fn kappa(&self,input:&CountInput<'_>,capacity:usize)->Result<Vec<Vec<f64>>,String> {
        let f=self.forward(input)?;
        Ok((0..self.roots).map(|z|CountLaw::negative_binomial(capacity,f.log_mu[z].exp(),Self::alpha(f.log_alpha[z])).logs().to_vec()).collect())
    }
    /// Add `weight` times the parameter gradient of an objective whose gradient in log κ_z(C)
    /// is `d_kappa`. Truncation renormalisation is differentiated exactly.
    pub fn accumulate(&self,input:&CountInput<'_>,capacity:usize,d_kappa:&[Vec<f64>],weight:f64,
        gradient:&mut [f64])->Result<(),String> {
        if gradient.len()!=self.parameters.len()||d_kappa.len()!=self.roots||d_kappa.iter().any(|row|row.len()!=capacity+1) {
            return Err("count network gradient shapes differ".into());
        }
        let f=self.forward(input)?;let (b1,w_mu,w_alpha)=self.offsets();let (a,b,c)=self.tail();let width=self.width();
        let log_tokens=(input.tokens as f64).ln();let mut hidden_gradient=vec![0.0;self.hidden];
        for z in 0..self.roots {
            let (mu,alpha)=(f.log_mu[z].exp(),Self::alpha(f.log_alpha[z]));
            let law=CountLaw::negative_binomial(capacity,mu,alpha);
            let slopes=(0..=capacity).map(|n|nb_log_pmf_gradient(n,mu,alpha)).collect::<Vec<_>>();
            let mean=slopes.iter().zip(law.logs()).fold((0.0,0.0),|acc,(g,l)|(acc.0+l.exp()*g.0,acc.1+l.exp()*g.1));
            let (mut g_mu,mut g_alpha)=(0.0,0.0);
            for (n,g) in slopes.iter().enumerate() {g_mu+=d_kappa[z][n]*(g.0-mean.0);g_alpha+=d_kappa[z][n]*(g.1-mean.1);}
            let clamped=f.log_alpha[z].clamp(LOG_ALPHA_RANGE.0,LOG_ALPHA_RANGE.1)!=f.log_alpha[z];
            let (g_mu,g_alpha)=(weight*g_mu,if clamped {0.0} else {weight*g_alpha});
            gradient[a+z]+=g_mu;gradient[b+z]+=g_mu*log_tokens;gradient[c+z]+=g_alpha;
            for j in 0..self.hidden {
                gradient[w_mu+z*self.hidden+j]+=g_mu*f.hidden[j];gradient[w_alpha+z*self.hidden+j]+=g_alpha*f.hidden[j];
                hidden_gradient[j]+=g_mu*self.parameters[w_mu+z*self.hidden+j]+g_alpha*self.parameters[w_alpha+z*self.hidden+j];
            }
        }
        for j in 0..self.hidden {
            let pre=hidden_gradient[j]*f.slope[j];gradient[b1+j]+=pre;
            for i in 0..width {gradient[j*width+i]+=pre*f.input[i];}
        }
        Ok(())
    }
    /// One AdamW step (decay on weight matrices only) on an update's accumulated gradient.
    pub fn step(&mut self,gradient:&[f64],documents:usize)->Result<(),String> {
        if gradient.len()!=self.parameters.len()||gradient.iter().any(|g|!g.is_finite()) {return Err("count network gradient is invalid".into());}
        self.adam_steps+=1;let t=self.adam_steps as i32;
        let (b1,w_mu,_)=self.offsets();let (a,_,_)=self.tail();let (c1,c2)=(1.0-BETA.0.powi(t),1.0-BETA.1.powi(t));
        for (index,&g) in gradient.iter().enumerate() {
            self.adam_first[index]=BETA.0*self.adam_first[index]+(1.0-BETA.0)*g;
            self.adam_second[index]=BETA.1*self.adam_second[index]+(1.0-BETA.1)*g*g;
            if index<b1||(index>=w_mu&&index<a) {self.parameters[index]-=LEARNING_RATE*WEIGHT_DECAY*self.parameters[index];}
            self.parameters[index]-=LEARNING_RATE*(self.adam_first[index]/c1)/((self.adam_second[index]/c2).sqrt()+1e-8);
        }
        self.updates+=1;self.documents+=documents as u64;
        self.validate()
    }
}

/// One update's count-network gradient and the count raw evidence of H049 (design §23,
/// ledger "raw_evidence"): observed-event losses by inventory kind, materialised and drawn
/// counts, births, removals and slot-calls of training's reverse calls.
#[derive(Debug,Clone,Default)]
pub struct CountUpdate {
    /// Gradient of the update's loss in the count network's parameters (empty until a document adds to it).
    pub gradient:Vec<f64>,
    pub documents:usize,
    pub exhaustive_documents:usize,pub partial_documents:usize,
    /// Σ -log P(B | s_j) at the attached state, unweighted, by inventory kind.
    pub exhaustive_observed_nll:f64,pub partial_observed_nll:f64,
    /// Σ over documents of M at the attached state and of the completion's clean count C.
    pub materialised:f64,pub completion_count:f64,
    /// Direct-branch complete-document loss -log P(X | s_j), unweighted, per kind [exhaustive, partial]:
    /// documents, sum and per-document maximum, so a gradient blow-up can be traced to its documents.
    pub complete_documents:[usize;2],pub complete_nll:[f64;2],pub complete_nll_max:[f64;2],
    /// Training's forward pairs (S_{j+1} -> S_j bridged toward X): pairs, births, removals, and the
    /// self-conditioning pass's slot-calls (detached rows).
    pub forward_pairs:usize,pub births:usize,pub removals:usize,pub slot_calls:usize,
    pub seconds:f64,
}
impl CountUpdate {
    pub fn merge(&mut self,other:Self) {
        if self.gradient.is_empty() {self.gradient=other.gradient;}
        else if !other.gradient.is_empty() {for (sum,value) in self.gradient.iter_mut().zip(other.gradient) {*sum+=value;}}
        self.documents+=other.documents;self.exhaustive_documents+=other.exhaustive_documents;self.partial_documents+=other.partial_documents;
        self.exhaustive_observed_nll+=other.exhaustive_observed_nll;self.partial_observed_nll+=other.partial_observed_nll;
        self.materialised+=other.materialised;self.completion_count+=other.completion_count;
        for kind in 0..2 {
            self.complete_documents[kind]+=other.complete_documents[kind];self.complete_nll[kind]+=other.complete_nll[kind];
            self.complete_nll_max[kind]=self.complete_nll_max[kind].max(other.complete_nll_max[kind]);
        }
        self.forward_pairs+=other.forward_pairs;self.births+=other.births;self.removals+=other.removals;
        self.slot_calls+=other.slot_calls;self.seconds+=other.seconds;
    }
    /// Apply the accumulated gradient once per update; without an exhaustive document there is
    /// no gradient and neither the parameters nor the Adam state move.
    pub fn apply(&self,network:&mut CountNetwork)->Result<(),String> {
        if self.gradient.is_empty() {return Ok(());}
        network.step(&self.gradient,self.exhaustive_documents)
    }
    pub fn report(&self,network:&CountNetwork)->Value {
        let mean=|sum:f64,count:usize|(count>0).then(||sum/count as f64);
        json!({"documents":self.documents,"exhaustive_documents":self.exhaustive_documents,"partial_documents":self.partial_documents,
            "exhaustive_observed_nll_mean":mean(self.exhaustive_observed_nll,self.exhaustive_documents),
            "partial_observed_nll_mean":mean(self.partial_observed_nll,self.partial_documents),
            "materialised_mean":mean(self.materialised,self.documents),"completion_count_mean":mean(self.completion_count,self.documents),
            "complete_nll":{"exhaustive":{"documents":self.complete_documents[0],"mean":mean(self.complete_nll[0],self.complete_documents[0]),
                    "max":(self.complete_documents[0]>0).then_some(self.complete_nll_max[0])},
                "partial":{"documents":self.complete_documents[1],"mean":mean(self.complete_nll[1],self.complete_documents[1]),
                    "max":(self.complete_documents[1]>0).then_some(self.complete_nll_max[1])}},
            "forward_pairs":self.forward_pairs,"births":self.births,"removals":self.removals,"slot_calls":self.slot_calls,
            "network_updates":network.updates,"network_documents":network.documents,"seconds":self.seconds})
    }
}

/// Mean of the detached encoder output over each document's tokens. `rows[row]` lists
/// `(first_token, tokens)` per document in packing order; returns one vector per document
/// in that order. One host upload of averaging weights, one batched matmul, one readback.
pub fn pooled_document_features(h_final:&burn::prelude::Tensor<3>,rows:&[Vec<(usize,usize)>])->Result<Vec<Vec<f32>>,String> {
    use burn::prelude::*;
    let [batch,tokens,width]=h_final.dims();
    if rows.len()!=batch {return Err("pooled features: row count differs from encoder output".into());}
    let documents=rows.iter().map(Vec::len).max().unwrap_or(0);
    if documents==0 {return Ok(Vec::new());}
    let mut weights=vec![0.0f32;batch*documents*tokens];
    for (row,list) in rows.iter().enumerate() {for (document,&(first,count)) in list.iter().enumerate() {
        if count==0||first+count>tokens {return Err("pooled features: document tokens outside the row".into());}
        for token in first..first+count {weights[(row*documents+document)*tokens+token]=1.0/count as f32;}
    }}
    let device=h_final.device();
    let weights=Tensor::<3>::from_data(TensorData::new(weights,[batch,documents,tokens]),&device);
    let pooled=weights.matmul(h_final.clone()).into_data().to_vec::<f32>().map_err(|error|format!("pooled features: {error:?}"))?;
    let mut result=Vec::new();
    for (row,list) in rows.iter().enumerate() {for document in 0..list.len() {
        let start=(row*documents+document)*width;result.push(pooled[start..start+width].to_vec());
    }}
    if result.iter().flatten().any(|x|!x.is_finite()) {return Err("pooled features: nonfinite encoder output".into());}
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dre_relations::count_node::{CountEvent,CountInputs};

    fn input(features:&[f32])->CountInput<'_> {CountInput {features,tokens:296,summary:[0.5,1.2,2.0]}}

    #[test]
    fn initial_network_is_h047_law_for_every_root_cpu() {
        let network=CountNetwork::initial(4,3,7);
        let kappa=network.kappa(&input(&[0.3,-1.0,2.0,0.5]),256).unwrap();
        let [a,b,c]=COUNT_PRIOR_FIT;let expected=CountLaw::negative_binomial(256,(a+b*296f64.ln()).exp(),c.exp());
        for row in &kappa {for (x,y) in row.iter().zip(expected.logs()) {assert!((x-y).abs()<1e-12);}}
        network.validate().unwrap();
    }

    /// The count evidence log Z_c(C) is the forward likelihood of the count observation: on a
    /// corrupted clean count, log Z_c(C) − log q_j(c_j | C) does not depend on C.
    #[test]
    fn count_evidence_is_the_observation_likelihood_cpu() {
        use dre_relations::count_field::{CountRandom,CountState};
        let law=std::sync::Arc::new(CountLaw::negative_binomial(9,6.0,0.3));
        for (time,clean) in [(1usize,4usize),(5,0),(11,9)] {
            let state=CountState::hidden(9,law.clone()).unwrap().corrupt(clean,time,&mut CountRandom::new(17,3,5,time)).unwrap();
            let offsets=state.soft_log().iter().enumerate().map(|(c,l)|l-state.log_marginal(c)).collect::<Vec<_>>();
            for offset in &offsets {assert!((offset-offsets[0]).abs()<1e-9,"time {time}: {offset} vs {}",offsets[0]);}
        }
    }

    /// Migrating a format 1 network drops τ and its moments and keeps κ, its Adam state and counters.
    #[test]
    fn format_one_migration_drops_tau_and_keeps_kappa_cpu() {
        let mut network=CountNetwork::initial(3,2,11);
        CountUpdate {gradient:vec![0.01;network.parameters.len()],exhaustive_documents:1,documents:3,..Default::default()}
            .apply(&mut network).unwrap();
        let mut old=network.clone();old.format=COUNT_NETWORK_FORMAT_TAU.into();
        old.parameters.push(0.037);old.adam_first.push(0.5);old.adam_second.push(0.25);
        assert!(old.validate().is_err());
        let (migrated,tau)=old.migrate_learned_tau().unwrap();
        assert_eq!(tau,0.037);assert_eq!(migrated,network);
        assert!(network.migrate_learned_tau().is_err());
    }

    /// An update whose documents are all partial adds no count gradient: parameters, Adam
    /// moments, step and document counters stay exactly as they were.
    #[test]
    fn partial_only_update_leaves_count_network_and_adam_state_unchanged_cpu() {
        let mut network=CountNetwork::initial(3,2,11);
        let first=CountUpdate {gradient:vec![0.01;network.parameters.len()],exhaustive_documents:1,documents:3,..Default::default()};
        first.apply(&mut network).unwrap();
        let before=network.clone();
        let mut partial=CountUpdate {documents:5,partial_documents:5,..Default::default()};
        partial.merge(CountUpdate {documents:2,partial_documents:2,..Default::default()});
        assert!(partial.gradient.is_empty());
        partial.apply(&mut network).unwrap();
        assert_eq!(network,before);
        assert_eq!((network.adam_steps,network.updates,network.documents),(1,1,1));
    }

    /// The count-parameter gradient of -log P(B | s) through the count node equals finite
    /// differences of the network's own parameters (G3 on the implemented chain rule).
    #[test]
    fn count_network_gradient_matches_finite_differences_cpu() {
        let mut network=CountNetwork::initial(3,2,11);
        let (_,w_mu,w_alpha)=network.offsets();
        for (index,value) in network.parameters.iter_mut().enumerate() {if index>=w_mu&&index<w_alpha+2*HIDDEN {*value=0.05*((index%7) as f64-3.0);}}
        let features=[0.2f32,-0.4,0.9];let capacity=5;
        let soft=[-2.0,-1.0,-1.5,-2.5,-1.2,-3.0];
        let slots=vec![vec![-0.2,-0.5],vec![-0.7,-0.1]];
        let objective=|network:&CountNetwork|{
            let inputs=CountInputs {root:vec![0.6f64.ln(),0.4f64.ln()],kappa:network.kappa(&input(&features),capacity).unwrap(),
                count_evidence:soft.to_vec(),positive:slots.clone(),empty:vec![vec![-0.3;2],vec![-0.9;2]],unmaterialised:0.0};
            let event=CountEvent {min:1,max:capacity,prefix:vec![vec![-0.4,-1.3]]};
            (-inputs.event_log_probability(&event),inputs.event_gradient(&event))
        };
        let (_,gradient)=objective(&network);
        let mut analytic=vec![0.0;network.parameters.len()];
        network.accumulate(&input(&features),capacity,&gradient.kappa,1.0,&mut analytic).unwrap();
        let h=1e-6;let mut worst:f64=0.0;
        for index in 0..network.parameters.len() {
            let mut up=network.clone();up.parameters[index]+=h;let mut down=network.clone();down.parameters[index]-=h;
            let numeric=(objective(&up).0-objective(&down).0)/(2.0*h);
            worst=worst.max((numeric-analytic[index]).abs());
        }
        assert!(worst<1e-6,"count network gradient differs from finite differences by {worst}");
        network.step(&analytic,1).unwrap();
    }
}
