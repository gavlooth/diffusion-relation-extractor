//! H047 count prior for the unlabelled slots of a training completion.
//!
//! A small MLP predicts a negative binomial NB(mu, alpha) for the number of facts in a
//! document from the detached mean encoder output and the token count. It is trained only
//! on exhaustively annotated documents (Re-DocRED), never on sampled completions and never
//! on unlabelled slots, and it runs on the host in f64: no diffusion gradient can reach it
//! and it adds nothing to the model optimizer, its gradient clip or the circuit flows.
//! Its only use is the cap m = E[N - L | N >= L] on the expected positive unlabelled slots
//! of a partially annotated document with L released facts (see
//! `TripletStep::unknown_count_tilt`). Extraction and validation never read it.
use burn::prelude::*;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use std::path::Path;

pub const COMPLETION_PRIOR_FILE:&str="completion_prior.json";
pub const COMPLETION_PRIOR_FORMAT:&str="dre-completion-prior-1";
pub const HIDDEN:usize=32;
/// Feature-free NB fit on all 3001 Re-DocRED training documents at the production token
/// count (experiments/results/H047-counts.json): log E[N] = a + b log T and log alpha.
/// Bootstrap 95%: a 0.460..1.224, b 0.373..0.508, log alpha -1.463..-1.325.
pub const REDOCRED_LOG_TOKEN_FIT:[f64;3]=[0.8338127756355762,0.44150233268737793,-1.3934786615071288];
/// Mean log token count of those documents; centres the MLP's token input only.
pub const REDOCRED_LOG_TOKEN_CENTER:f64=5.649764588269023;
/// Optimizer settings are guesses (H047 names them), not measured optima.
pub const WARM_LEARNING_RATE:f64=1e-2;
pub const ONLINE_LEARNING_RATE:f64=1e-3;
pub const WEIGHT_DECAY:f64=1e-4;
pub const WARM_EPOCHS:usize=3000;
/// f64 lgamma differences lose precision for 1/alpha beyond e^10; outside this range the
/// dispersion is held at the limit and receives no gradient.
const LOG_ALPHA_RANGE:(f64,f64)=(-10.0,5.0);
const BETA:(f64,f64)=(0.9,0.999);

/// One exhaustively annotated document: detached mean encoder output, tokens, fact count.
#[derive(Debug,Clone,PartialEq)]
pub struct CountExample {pub features:Vec<f32>,pub tokens:usize,pub facts:usize}

/// One microbatch's (or update's) exhaustive count examples and brake summary. Sums are over
/// partially annotated documents with unlabelled slots; `braked` counts λ > 0.
#[derive(Debug,Clone,Default,PartialEq)]
pub struct CompletionPriorUpdate {
    pub examples:Vec<CountExample>,
    pub documents:usize,pub braked:usize,pub clamped:usize,
    pub cap_positives:f64,pub untilted_positives:f64,pub tilted_positives:f64,
    /// Clamped documents' achieved expected positives (reported, H047 review).
    pub clamped_achieved_positives:f64,
    pub seconds:f64,
}
impl CompletionPriorUpdate {
    pub fn merge(&mut self,other:Self) {
        self.examples.extend(other.examples);self.documents+=other.documents;self.braked+=other.braked;
        self.clamped+=other.clamped;self.cap_positives+=other.cap_positives;self.untilted_positives+=other.untilted_positives;
        self.tilted_positives+=other.tilted_positives;self.clamped_achieved_positives+=other.clamped_achieved_positives;
        self.seconds+=other.seconds;
    }
    pub fn report(&self,online_nll:Option<f64>,prior:&CompletionPrior)->Value {
        json!({"partial_documents":self.documents,"braked_documents":self.braked,"clamped_documents":self.clamped,
            "cap_positives":self.cap_positives,"untilted_positives":self.untilted_positives,"tilted_positives":self.tilted_positives,
            "clamped_achieved_positives":self.clamped_achieved_positives,"exhaustive_documents":self.examples.len(),
            "online_nll_before_step":online_nll,"online_updates":prior.online_updates,"online_documents":prior.online_documents,
            "seconds":self.seconds})
    }
}

/// One document's predicted fact count: NB(mean, alpha), its variance and one quantile.
#[derive(Debug,Clone,Copy,PartialEq,Serialize)]
pub struct CountPrediction {pub mean:f64,pub variance:f64,pub alpha:f64,pub quantile:usize,pub probability:f64}

#[derive(Debug,Clone,PartialEq,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionPrior {
    pub format:String,
    pub input_width:usize,
    pub hidden:usize,
    pub feature_mean:Vec<f64>,
    pub feature_scale:Vec<f64>,
    /// W1 `[hidden, input_width + 1]`, b1, w_mu, w_alpha (`[hidden]` each), then a, b, c.
    pub parameters:Vec<f64>,
    pub adam_first:Vec<f64>,
    pub adam_second:Vec<f64>,
    pub adam_steps:u64,
    pub online_updates:u64,
    pub online_documents:u64,
    pub provenance:Value,
}

/// Unique (subject entity, object entity, label) facts other than NO_RELATION.
pub fn released_positive_facts(record:&crate::data::Record)->usize {
    record.relations.iter().filter(|relation|relation.label!="NO_RELATION")
        .map(|relation|(relation.subject,relation.object,relation.label.as_str()))
        .collect::<std::collections::BTreeSet<_>>().len()
}

pub fn lgamma(x:f64)->f64 {
    const G:[f64;9]=[0.99999999999980993,676.5203681218851,-1259.1392167224028,771.32342877765313,
        -176.61502916214059,12.507343278686905,-0.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];
    if x<0.5 {return (std::f64::consts::PI/(std::f64::consts::PI*x).sin().abs()).ln()-lgamma(1.0-x);}
    let x=x-1.0;let t=x+7.5;
    let a=G[0]+(1..9).map(|i|G[i]/(x+i as f64)).sum::<f64>();
    0.5*(2.0*std::f64::consts::PI).ln()+(x+0.5)*t.ln()-t+a.ln()
}
pub fn digamma(mut x:f64)->f64 {
    let mut result=0.0;
    while x<6.0 {result-=1.0/x;x+=1.0;}
    let f=1.0/(x*x);
    result+x.ln()-0.5/x-f*(1.0/12.0-f*(1.0/120.0-f*(1.0/252.0-f*(1.0/240.0-f/132.0))))
}
pub fn nb_log_pmf(n:usize,mu:f64,alpha:f64)->f64 {
    let (n,r)=(n as f64,1.0/alpha);
    lgamma(n+r)-lgamma(r)-lgamma(n+1.0)+r*(r/(r+mu)).ln()+n*(mu/(r+mu)).ln()
}
/// Negative log likelihood and its derivatives in log mu and log alpha.
pub fn nb_nll(n:usize,log_mu:f64,log_alpha:f64)->(f64,f64,f64) {
    let clamped=log_alpha.clamp(LOG_ALPHA_RANGE.0,LOG_ALPHA_RANGE.1);
    let (mu,alpha)=(log_mu.exp(),clamped.exp());let (count,r)=(n as f64,1.0/alpha);
    let d_log_mu=count-(count+r)*mu/(r+mu);
    let d_r=digamma(count+r)-digamma(r)+(r/(r+mu)).ln()+1.0-(count+r)/(r+mu);
    let d_log_alpha=if clamped==log_alpha {-r*d_r} else {0.0};
    (-nb_log_pmf(n,mu,alpha),-d_log_mu,-d_log_alpha)
}
/// E[N - L | N >= L] under NB(mu, alpha); strictly positive for finite parameters.
pub fn expected_excess(lower:usize,mu:f64,alpha:f64)->f64 {
    let (r,p)=(1.0/alpha,mu/(1.0/alpha+mu));
    let mut log=nb_log_pmf(lower,mu,alpha);let mut maximum=log;let mut logs=Vec::new();
    for n in lower.. {
        logs.push(log);maximum=maximum.max(log);
        let k=(n-lower) as f64;
        if k>50.0&&n as f64>4.0*mu+50.0&&log<maximum-40.0 {break;}
        log+=((n as f64+r)/(n as f64+1.0)).ln()+p.ln();
    }
    let (mut mass,mut excess)=(0.0,0.0);
    for (k,&log) in logs.iter().enumerate() {let weight=(log-maximum).exp();mass+=weight;excess+=k as f64*weight;}
    excess/mass
}

fn splitmix(state:&mut u64)->u64 {
    *state=state.wrapping_add(0x9e3779b97f4a7c15);let mut z=*state;
    z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)
}
fn unit(state:&mut u64)->f64 {((splitmix(state)>>11) as f64+0.5)/(1u64<<53) as f64}
fn silu(x:f64)->(f64,f64) {let s=1.0/(1.0+(-x).exp());(x*s,s*(1.0+x*(1.0-s)))}

struct Forward {input:Vec<f64>,hidden:Vec<f64>,slope:Vec<f64>,log_mu:f64,log_alpha:f64}

impl CompletionPrior {
    /// The untrained MLP: hidden contributions start at zero, so it equals the
    /// feature-free Re-DocRED fit exactly until it sees exhaustive counts.
    pub fn initial(input_width:usize,seed:u64)->Self {
        let width=input_width+1;let mut parameters=vec![0.0;HIDDEN*width+3*HIDDEN+3];
        let mut state=seed;let scale=(1.0/width as f64).sqrt();
        for weight in &mut parameters[..HIDDEN*width] {
            let (u,v)=(unit(&mut state),unit(&mut state));
            *weight=scale*(-2.0*u.ln()).sqrt()*(2.0*std::f64::consts::PI*v).cos();
        }
        let tail=parameters.len()-3;parameters[tail..].copy_from_slice(&REDOCRED_LOG_TOKEN_FIT);
        let count=parameters.len();
        Self {format:COMPLETION_PRIOR_FORMAT.into(),input_width,hidden:HIDDEN,feature_mean:vec![0.0;input_width],
            feature_scale:vec![1.0;input_width],parameters,adam_first:vec![0.0;count],adam_second:vec![0.0;count],
            adam_steps:0,online_updates:0,online_documents:0,
            provenance:json!({"initialization":"feature-free Re-DocRED NB fit, hidden contributions zero","seed":seed.to_string()})}
    }
    fn width(&self)->usize {self.input_width+1}
    /// Start of b1, w_mu and w_alpha; W1 occupies the first `hidden * width` entries.
    fn offsets(&self)->(usize,usize,usize) {
        let b1=self.hidden*self.width();(b1,b1+self.hidden,b1+2*self.hidden)
    }
    pub fn validate(&self)->Result<(),String> {
        let count=self.hidden*self.width()+3*self.hidden+3;
        if self.format!=COMPLETION_PRIOR_FORMAT {return Err(format!("completion prior format {} is not {COMPLETION_PRIOR_FORMAT}",self.format));}
        if self.parameters.len()!=count||self.adam_first.len()!=count||self.adam_second.len()!=count
            ||self.feature_mean.len()!=self.input_width||self.feature_scale.len()!=self.input_width {
            return Err("completion prior parameter shapes differ from its declared widths".into());
        }
        if self.parameters.iter().chain(&self.feature_mean).chain(&self.feature_scale).any(|x|!x.is_finite())
            ||self.feature_scale.iter().any(|&x|x<=0.0) {return Err("completion prior holds nonfinite values".into());}
        Ok(())
    }
    pub fn load(bundle:&Path)->Result<Self,String> {
        let path=bundle.join(COMPLETION_PRIOR_FILE);
        let prior:Self=serde_json::from_slice(&std::fs::read(&path).map_err(|error|format!("{}: {error}",path.display()))?)
            .map_err(|error|format!("{}: {error}",path.display()))?;
        prior.validate()?;Ok(prior)
    }
    pub fn write(&self,directory:&Path)->Result<(),String> {
        self.validate()?;let path=directory.join(COMPLETION_PRIOR_FILE);
        std::fs::write(&path,serde_json::to_vec(self).map_err(|error|error.to_string())?).map_err(|error|format!("{}: {error}",path.display()))
    }

    fn forward(&self,features:&[f32],tokens:usize)->Result<Forward,String> {
        if features.len()!=self.input_width {return Err(format!("completion prior expects {} features, got {}",self.input_width,features.len()));}
        if tokens==0 {return Err("completion prior needs a nonempty document".into());}
        let log_tokens=(tokens as f64).ln();
        let mut input=features.iter().zip(&self.feature_mean).zip(&self.feature_scale)
            .map(|((&x,&mean),&scale)|(f64::from(x)-mean)/scale).collect::<Vec<_>>();
        input.push(log_tokens-REDOCRED_LOG_TOKEN_CENTER);
        let (b1,w_mu,w_alpha)=self.offsets();let width=self.width();
        let mut hidden=vec![0.0;self.hidden];let mut slope=vec![0.0;self.hidden];
        let p=&self.parameters;let tail=p.len()-3;
        let (mut log_mu,mut log_alpha)=(p[tail]+p[tail+1]*log_tokens,p[tail+2]);
        for j in 0..self.hidden {
            let pre=p[b1+j]+(0..width).map(|i|p[j*width+i]*input[i]).sum::<f64>();
            let (value,derivative)=silu(pre);hidden[j]=value;slope[j]=derivative;
            log_mu+=p[w_mu+j]*value;log_alpha+=p[w_alpha+j]*value;
        }
        Ok(Forward {input,hidden,slope,log_mu,log_alpha})
    }
    /// Reusable per-document count prediction (H047; also the slot-count input for SparseSlots):
    /// NB mean, variance mu + alpha mu^2, and the nearest-rank quantile at `probability`.
    pub fn count(&self,features:&[f32],tokens:usize,probability:f64)->Result<CountPrediction,String> {
        if !(0.0..1.0).contains(&probability) {return Err(format!("count quantile {probability} outside [0, 1)"));}
        let (mu,alpha)=self.predict(features,tokens)?;
        let (mut cumulative,mut quantile)=(0.0,0usize);
        while {cumulative+=nb_log_pmf(quantile,mu,alpha).exp();cumulative<probability} {quantile+=1;}
        Ok(CountPrediction {mean:mu,variance:mu+alpha*mu*mu,alpha,quantile,probability})
    }
    /// Predicted (mu, alpha) of the document's fact count.
    pub fn predict(&self,features:&[f32],tokens:usize)->Result<(f64,f64),String> {
        let f=self.forward(features,tokens)?;
        Ok((f.log_mu.exp(),f.log_alpha.clamp(LOG_ALPHA_RANGE.0,LOG_ALPHA_RANGE.1).exp()))
    }
    /// Cap on the expected positive unlabelled slots given `released` labelled facts.
    pub fn missing_facts(&self,features:&[f32],tokens:usize,released:usize)->Result<f64,String> {
        let (mu,alpha)=self.predict(features,tokens)?;let cap=expected_excess(released,mu,alpha);
        if !cap.is_finite()||cap<=0.0 {return Err(format!("nonpositive or nonfinite missing-fact cap {cap}"));}
        Ok(cap)
    }
    /// Mean NB negative log likelihood and its parameter gradient over `examples`.
    fn loss(&self,examples:&[CountExample])->Result<(f64,Vec<f64>),String> {
        let (b1,w_mu,w_alpha)=self.offsets();let width=self.width();let tail=self.parameters.len()-3;
        let mut gradient=vec![0.0;self.parameters.len()];let mut total=0.0;
        for example in examples {
            let f=self.forward(&example.features,example.tokens)?;
            let (nll,g_mu,g_alpha)=nb_nll(example.facts,f.log_mu,f.log_alpha);total+=nll;
            gradient[tail]+=g_mu;gradient[tail+1]+=g_mu*(example.tokens as f64).ln();gradient[tail+2]+=g_alpha;
            for j in 0..self.hidden {
                gradient[w_mu+j]+=g_mu*f.hidden[j];gradient[w_alpha+j]+=g_alpha*f.hidden[j];
                let pre=(g_mu*self.parameters[w_mu+j]+g_alpha*self.parameters[w_alpha+j])*f.slope[j];
                gradient[b1+j]+=pre;
                for i in 0..width {gradient[j*width+i]+=pre*f.input[i];}
            }
        }
        let scale=1.0/examples.len() as f64;for g in &mut gradient {*g*=scale;}
        Ok((total*scale,gradient))
    }
    /// Mean NB negative log likelihood of `examples`.
    pub fn mean_nll(&self,examples:&[CountExample])->Result<f64,String> {
        let mut total=0.0;
        for example in examples {let f=self.forward(&example.features,example.tokens)?;total+=nb_nll(example.facts,f.log_mu,f.log_alpha).0;}
        Ok(total/examples.len().max(1) as f64)
    }
    /// One AdamW step (decay on the weight matrices only).
    fn adam(&mut self,gradient:&[f64],rate:f64) {
        self.adam_steps+=1;let t=self.adam_steps as i32;
        let (b1,_,_)=self.offsets();let tail=self.parameters.len()-3;
        let (c1,c2)=(1.0-BETA.0.powi(t),1.0-BETA.1.powi(t));
        for (index,&g) in gradient.iter().enumerate() {
            self.adam_first[index]=BETA.0*self.adam_first[index]+(1.0-BETA.0)*g;
            self.adam_second[index]=BETA.1*self.adam_second[index]+(1.0-BETA.1)*g*g;
            let decayed=index<b1||(index>=b1+self.hidden&&index<tail);
            if decayed {self.parameters[index]-=rate*WEIGHT_DECAY*self.parameters[index];}
            self.parameters[index]-=rate*(self.adam_first[index]/c1)/((self.adam_second[index]/c2).sqrt()+1e-8);
        }
    }
    /// One online step on an update's exhaustive documents; returns their mean NLL before the step.
    pub fn online_step(&mut self,examples:&[CountExample])->Result<Option<f64>,String> {
        if examples.is_empty() {return Ok(None);}
        let (nll,gradient)=self.loss(examples)?;
        self.adam(&gradient,ONLINE_LEARNING_RATE);
        self.online_updates+=1;self.online_documents+=examples.len() as u64;
        self.validate()?;Ok(Some(nll))
    }
    /// Warm start on exhaustive documents: standardize features on `fit`, full-batch AdamW,
    /// keep the epoch with the lowest `stop` NLL. Returns the per-epoch curve.
    pub fn warm_start(&mut self,fit:&[CountExample],stop:&[CountExample])->Result<Value,String> {
        if fit.is_empty()||stop.is_empty() {return Err("warm start needs fitting and early-stopping documents".into());}
        for i in 0..self.input_width {
            let mean=fit.iter().map(|e|f64::from(e.features[i])).sum::<f64>()/fit.len() as f64;
            let variance=fit.iter().map(|e|(f64::from(e.features[i])-mean).powi(2)).sum::<f64>()/fit.len() as f64;
            self.feature_mean[i]=mean;self.feature_scale[i]=variance.sqrt().max(1e-6);
        }
        let initial=(self.mean_nll(fit)?,self.mean_nll(stop)?);
        let mut best=(initial.1,0usize,self.parameters.clone());let mut curve=Vec::new();
        for epoch in 1..=WARM_EPOCHS {
            let (nll,gradient)=self.loss(fit)?;self.adam(&gradient,WARM_LEARNING_RATE);
            let held=self.mean_nll(stop)?;
            if epoch%25==0||epoch==1 {curve.push(json!({"epoch":epoch,"fit_nll_before_step":nll,"stop_nll":held}));}
            if held<best.0 {best=(held,epoch,self.parameters.clone());}
        }
        self.parameters=best.2;
        let count=self.parameters.len();self.adam_first=vec![0.0;count];self.adam_second=vec![0.0;count];self.adam_steps=0;
        self.validate()?;
        Ok(json!({"fit_documents":fit.len(),"stop_documents":stop.len(),"initial_fit_nll":initial.0,"initial_stop_nll":initial.1,
            "best_epoch":best.1,"best_stop_nll":best.0,"final_fit_nll":self.mean_nll(fit)?,"epochs":WARM_EPOCHS,
            "learning_rate":WARM_LEARNING_RATE,"weight_decay":WEIGHT_DECAY,"curve":curve,
            "optimizer_after_warm_start":"Adam moments reset; online steps start from step 0"}))
    }
}

/// Mean of the detached encoder output over each document's tokens. `rows[row]` lists
/// `(first_token, tokens)` per document in packing order; returns one vector per document
/// in that order. One host upload of averaging weights, one batched matmul, one readback.
pub fn pooled_document_features(h_final:&Tensor<3>,rows:&[Vec<(usize,usize)>])->Result<Vec<Vec<f32>>,String> {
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

    #[test]
    fn nb_gradients_match_finite_differences_cpu() {
        for (n,log_mu,log_alpha) in [(0usize,1.2,-1.4),(7,2.0,-0.3),(31,3.1,-2.2),(3,-0.5,0.7)] {
            let (_,g_mu,g_alpha)=nb_nll(n,log_mu,log_alpha);let h=1e-6;
            let numeric_mu=(nb_nll(n,log_mu+h,log_alpha).0-nb_nll(n,log_mu-h,log_alpha).0)/(2.0*h);
            let numeric_alpha=(nb_nll(n,log_mu,log_alpha+h).0-nb_nll(n,log_mu,log_alpha-h).0)/(2.0*h);
            assert!((g_mu-numeric_mu).abs()<1e-6,"d/dlog mu {g_mu} vs {numeric_mu}");
            assert!((g_alpha-numeric_alpha).abs()<1e-6,"d/dlog alpha {g_alpha} vs {numeric_alpha}");
        }
        let total:f64=(0..2000).map(|n|nb_log_pmf(n,12.0,0.25).exp()).sum();
        assert!((total-1.0).abs()<1e-9,"NB mass {total}");
    }

    #[test]
    fn expected_excess_matches_direct_sum_and_stays_positive_cpu() {
        for (lower,mu,alpha) in [(0usize,12.6,0.248),(3,12.6,0.248),(40,5.0,0.3),(2,0.2,1.0)] {
            let probabilities=(0..5000).map(|n|nb_log_pmf(n,mu,alpha).exp()).collect::<Vec<_>>();
            let mass:f64=probabilities[lower..].iter().sum();
            let excess:f64=probabilities[lower..].iter().enumerate().map(|(k,p)|k as f64*p).sum::<f64>()/mass;
            let actual=expected_excess(lower,mu,alpha);
            assert!(actual>0.0&&(actual-excess).abs()<1e-6*(1.0+excess),"({lower},{mu},{alpha}): {actual} vs {excess}");
        }
        assert!((expected_excess(0,12.6,0.248)-12.6).abs()<1e-6,"no labels: the cap is the mean");
    }

    #[test]
    fn initial_prior_equals_feature_free_fit_and_gradients_check_cpu() {
        let prior=CompletionPrior::initial(4,7);
        let (mu,alpha)=prior.predict(&[0.3,-1.0,2.0,0.5],296).unwrap();
        let [a,b,c]=REDOCRED_LOG_TOKEN_FIT;
        assert!((mu-(a+b*296f64.ln()).exp()).abs()<1e-9&&(alpha-c.exp()).abs()<1e-12);
        let mut prior=prior;let tail=prior.parameters.len()-3;let (_,w_mu,w_alpha)=prior.offsets();
        for j in 0..HIDDEN {prior.parameters[w_mu+j]=0.01*(j as f64-15.0);prior.parameters[w_alpha+j]=0.005*(7.0-j as f64);}
        let examples=vec![CountExample {features:vec![0.3,-1.0,2.0,0.5],tokens:296,facts:21},
            CountExample {features:vec![-0.7,0.4,0.1,1.5],tokens:520,facts:44}];
        let (_,gradient)=prior.loss(&examples).unwrap();
        for index in [0usize,17,4*5+3,w_mu+2,w_alpha+30,tail,tail+1,tail+2] {
            let h=1e-6;let mut plus=prior.clone();plus.parameters[index]+=h;let mut minus=prior.clone();minus.parameters[index]-=h;
            let numeric=(plus.mean_nll(&examples).unwrap()-minus.mean_nll(&examples).unwrap())/(2.0*h);
            assert!((gradient[index]-numeric).abs()<1e-6*(1.0+numeric.abs()),"parameter {index}: {} vs {numeric}",gradient[index]);
        }
    }

    #[test]
    fn warm_start_learns_a_feature_signal_and_round_trips_cpu() {
        let mut state=11u64;
        let examples=(0..400).map(|i| {
            let signal=unit(&mut state)*2.0-1.0;let tokens=200+(i%7)*60;
            let mu=(1.0+0.45*(tokens as f64).ln()+0.8*signal).exp();
            // Deterministic count near the mean keeps the test exact without sampling.
            CountExample {features:vec![signal as f32,(unit(&mut state)-0.5) as f32],tokens,facts:mu.round() as usize}
        }).collect::<Vec<_>>();
        let (fit,stop)=examples.split_at(320);
        let mut prior=CompletionPrior::initial(2,3);let before=prior.mean_nll(stop).unwrap();
        let report=prior.warm_start(fit,stop).unwrap();
        assert!(report["best_stop_nll"].as_f64().unwrap()<before-0.1,"feature signal must lower held-out NLL: {report}");
        let directory=std::env::temp_dir().join(format!("completion-prior-{}",std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();prior.write(&directory).unwrap();
        assert_eq!(CompletionPrior::load(&directory).unwrap(),prior);std::fs::remove_dir_all(&directory).unwrap();
        let mut online=prior.clone();let previous=online.parameters.clone();
        assert!(online.online_step(&fit[..4]).unwrap().is_some());assert_ne!(online.parameters,previous);
        assert_eq!(online.online_step(&[]).unwrap(),None);assert_eq!(online.online_updates,1);
    }
}
