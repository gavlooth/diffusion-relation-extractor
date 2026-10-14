//! Categorical source-span pointers, never source-token generation (spec §6.2–§6.5).
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, softmax};
use crate::entities::PairFeatures;
use crate::plan::{SlotPlan, boolean, float, int};
use crate::state::{DenoiseSchedule, SoftState, StepOutput};
use crate::denoiser::{AnnotationDenoiser, DocumentCache};
use crate::plan::SlotTensors;

#[derive(Module, Debug)]
pub struct PointerHead {
    pub subject_query: Linear,
    pub object_query: Linear,
    pub subject_mask: Param<Tensor<1>>,
    pub object_mask: Param<Tensor<1>>,
    pub none: Param<Tensor<1>>,
}
impl PointerHead {
    pub fn new(hidden:usize,device:&Device)->Self {
        let square=|| LinearConfig::new(hidden,hidden).with_bias(false).init(device);
        let embedding=|| Initializer::Normal { mean:0.0,std:0.02 }.init([hidden],device);
        Self {subject_query:square(),object_query:square(),subject_mask:embedding(),object_mask:embedding(),none:embedding()}
    }
    pub fn logits(&self, hidden:Tensor<3>, bank:&PointerBank, range:std::ops::Range<usize>) -> PointerLogits {
        let [b,_,h]=hidden.dims();
        let mask=bank.outside.clone().slice([0..b,range]);
        let key=bank.spans.clone().swap_dims(1,2);
        let score=|head:&Linear| (head.forward(hidden.clone()).matmul(key.clone())/(h as f64).sqrt()).mask_fill(mask.clone(),f32::NEG_INFINITY);
        PointerLogits {subject:score(&self.subject_query),object:score(&self.object_query)}
    }
    pub fn fields(&self,state:&PointerState,bank:&PointerBank)->(Tensor<3>,Tensor<3>) {
        let [b,m,_]=state.subject.dims(); let h=bank.spans.dims()[2];
        let embed=|distribution:Tensor<3>,rho:Tensor<3>,mask:&Param<Tensor<1>>| {
            rho.clone().neg().add_scalar(1.0)*mask.val().reshape([1,1,h])+rho*distribution.matmul(bank.spans.clone())
        };
        (embed(state.subject.clone(),state.visibility.clone().slice([0..b,0..m,0..1]),&self.subject_mask),
         embed(state.object.clone(),state.visibility.clone().slice([0..b,0..m,1..2]),&self.object_mask))
    }
}
/// One row contains all proposed spans of its packed documents, followed by NONE. A slot may only point into
/// its own document; NONE is always legal. `span_indices` maps bank entries to the pair encoder entity table.
#[derive(Debug,Clone)]
pub struct PointerBank { pub spans:Tensor<3>, pub outside:Tensor<3,Bool>, pub prior:Tensor<3>, pub span_indices:Vec<Vec<usize>>, pub none:usize }
impl PointerBank {
    pub fn from_plan(plan:&SlotPlan,pairs:&PairFeatures,none:Tensor<1>)->Self {
        let (b,m,h)=(plan.batch(),plan.slots_per_row(),pairs.entities.dims()[1]);
        let device=pairs.entities.device();
        let indices:Vec<Vec<usize>>=(0..b).map(|row| (0..plan.documents_in_row(row)).flat_map(|d| (0..plan.document_entity_count(row,d)).map(move |e| plan.entity_index(row,d,e))).collect()).collect();
        let e=indices.iter().map(Vec::len).max().unwrap_or(0);
        let mut gathered=vec![0i32;b*(e+1)];
        let mut missing=vec![true;b*(e+1)];
        for (row,list) in indices.iter().enumerate() { for (k,&i) in list.iter().enumerate() {gathered[row*(e+1)+k]=i as i32;missing[row*(e+1)+k]=false;} }
        let spans=if plan.entity_count()==0 {Tensor::zeros([b,e+1,h],&device)} else {pairs.entities.clone().select(0,int(gathered,[b*(e+1)],&device)).reshape([b,e+1,h])};
        let spans=spans.mask_where(boolean(missing,[b,e+1],&device).unsqueeze_dim::<3>(2),none.reshape([1,1,h]).expand([b,e+1,h]));
        let mut outside=vec![true;b*m*(e+1)]; let mut prior=vec![0.0;b*m*(e+1)];
        for row in 0..b { for k in 0..m {
            let base=(row*m+k)*(e+1);
            let legal:Vec<usize>=match plan.slot(row,k) {
                Some(slot)=> {let start=(0..slot.document).map(|d|plan.document_entity_count(row,d)).sum::<usize>(); (start..start+plan.document_entity_count(row,slot.document)).chain(std::iter::once(e)).collect()},
                None=>vec![e],
            };
            for &j in &legal {outside[base+j]=false;prior[base+j]=1.0/legal.len() as f32;}
        }}
        Self {spans,outside:boolean(outside,[b,m,e+1],&device),prior:float(prior,[b,m,e+1],&device),span_indices:indices,none:e}
    }
}
#[derive(Debug,Clone)]
pub struct PointerLogits { pub subject:Tensor<3>, pub object:Tensor<3> }
#[derive(Debug,Clone)]
pub struct PointerState {
    pub subject:Tensor<3>, pub object:Tensor<3>,
    /// Subject/object rho, `[B,M,2]`.
    pub visibility:Tensor<3>,
    /// Subject/object observation indicators, `[B,M,2]` (1 is immutable).
    pub observed:Tensor<3>,
}
impl PointerState {
    /// Observed bank indices may be supplied independently for each field; all others start at legal priors.
    pub fn initial(bank:&PointerBank,subject:&[Option<usize>],object:&[Option<usize>])->Self {
        let [b,m,e]=bank.prior.dims(); assert_eq!(subject.len(),b*m);assert_eq!(object.len(),b*m);
        let device=bank.spans.device();
        let outside=bank.outside.clone().into_data().try_to_vec_as::<bool>().expect("pointer mask");
        let mut visibility=vec![0.0;b*m*2];
        let mut make=|values:&[Option<usize>],field:usize| {
            let mut targets=vec![0.0;b*m*e];
            for (i,value) in values.iter().enumerate() {if let Some(v)=value {assert!(*v<e && !outside[i*e+v],"observed pointer outside its document"); targets[i*e+v]=1.0; visibility[i*2+field]=1.0;}}
            let mask=float(values.iter().map(|x|if x.is_some(){1.0}else{0.0}).collect(),[b,m,1],&device);
            bank.prior.clone()*mask.clone().neg().add_scalar(1.0)+float(targets,[b,m,e],&device)*mask
        };
        let subject=make(subject,0);let object=make(object,1);
        let observed=float(visibility,[b,m,2],&device);
        Self {subject,object,visibility:observed.clone(),observed}
    }
    pub fn masked(bank:&PointerBank)->Self {
        let [b,m,_]=bank.prior.dims();
        let observed=Tensor::zeros([b,m,2],&bank.spans.device());
        Self {subject:bank.prior.clone(),object:bank.prior.clone(),visibility:observed.clone(),observed}
    }
    pub fn update(&self,logits:&PointerLogits,schedule:&DenoiseSchedule)->Self {
        let [b,m,_]=self.subject.dims();
        let blend=|old:Tensor<3>,new:Tensor<3>,field:usize| {
            let eta=self.observed.clone().slice([0..b,0..m,field..field+1]).neg().add_scalar(1.0)*schedule.eta;
            old*eta.clone().neg().add_scalar(1.0)+softmax(new/schedule.temperature,2)*eta
        };
        Self {subject:blend(self.subject.clone(),logits.subject.clone(),0),object:blend(self.object.clone(),logits.object.clone(),1),visibility:(self.visibility.clone()+self.observed.clone().neg().add_scalar(1.0)*schedule.visibility_step()).clamp(0.0,1.0),observed:self.observed.clone()}
    }

    /// Field-local adaptive transition with the annotation scheduler's margin and regret rules.
    /// Observed values and rho=1 never change.
    pub fn update_with_policy(&self, logits: &PointerLogits, schedule: &DenoiseSchedule,
        policy: &crate::diffusion_scheduler::RefinementPolicy) -> Self {
        let [b,m,_]=self.subject.dims();
        let transition=|old:&Tensor<3>,logits:&Tensor<3>,field:usize| {
            let observed=self.observed.clone().slice([0..b,0..m,field..field+1]);
            let rho=self.visibility.clone().slice([0..b,0..m,field..field+1]);
            let (next,visibility)=crate::diffusion_scheduler::update_field(old,logits,&rho,schedule,policy);
            let masked=observed.clone().neg().add_scalar(1.0);
            (next*masked.clone()+old.clone()*observed.clone(),visibility*masked+observed)
        };
        let (subject,subject_rho)=transition(&self.subject,&logits.subject,0);
        let (object,object_rho)=transition(&self.object,&logits.object,1);
        Self {subject,object,visibility:Tensor::cat(vec![subject_rho,object_rho],2),observed:self.observed.clone()}
    }
}
#[derive(Debug,Clone)]
pub struct PointerStepOutput {pub annotations:StepOutput,pub pointers:PointerLogits}
#[derive(Debug,Clone)]
pub struct PointerDenoiseOutput {pub annotations:SoftState,pub pointers:PointerState,pub last:Option<PointerStepOutput>,pub steps:usize}
impl AnnotationDenoiser {
    /// All candidate slots retain their proposed-pair features, but both pointer annotations are masked and
    /// revisable. This entry point cannot be mistaken for provided-entity inference.
    pub fn run_pointer(&self,plan:&SlotPlan,pairs:&PairFeatures,cache:&DocumentCache,slots:&SlotTensors,bank:&PointerBank,schedule:&DenoiseSchedule,relation_prior:Option<&[f32]>)->PointerDenoiseOutput {
        self.check_schedule(schedule);
        let mut annotations=SoftState::initial(plan,slots,self.labels(),relation_prior,&pairs.pairs.device());
        let mut pointers=PointerState::masked(bank);let mut last=None;
        if slots.slots_per_row==0 {return PointerDenoiseOutput {annotations,pointers,last,steps:0};}
        for _ in 0..schedule.steps {
            let output=self.step_pointer(pairs,cache,slots,&annotations,&pointers,bank,schedule.slot_chunk);
            annotations=annotations.update(&output.annotations,schedule);pointers=pointers.update(&output.pointers,schedule);last=Some(output);
        }
        PointerDenoiseOutput {annotations,pointers,last,steps:schedule.steps}
    }
}
/// A field's weighted CE numerator and supervision mass. Keep fields separate when accumulating
/// physical microbatches: independently observed endpoints need not have the same denominator.
#[derive(Debug, Clone)]
pub struct PointerFieldLoss {
    pub numerator: Tensor<1>,
    pub mass: Tensor<1>,
}
impl PointerFieldLoss {
    pub fn mean(&self) -> Tensor<1> {
        // Only zero mass is replaced. Fractional positive masses must never be floored to one.
        let zero = self.mass.clone().equal_elem(0.0);
        self.numerator.clone() / self.mass.clone().mask_fill(zero, 1.0)
    }
}

/// Uniform targets over legal alternatives; unknown and observed fields contribute zero mass.
pub fn pointer_loss_fields(logits:&PointerLogits,state:&PointerState,subject:Tensor<3>,object:Tensor<3>,weights:Tensor<3>)->[PointerFieldLoss; 2] {
    let [b,m,_]=state.subject.dims();
    let active=weights*state.observed.clone().neg().add_scalar(1.0);
    let ce=|logits:Tensor<3>,target:Tensor<3>,field:usize| {
        let w=active.clone().slice([0..b,0..m,field..field+1]);
        let logp=log_softmax(logits,2).mask_fill(target.clone().equal_elem(0.0),0.0);
        PointerFieldLoss { numerator:(logp*target*w.clone()).sum().neg(), mass:w.sum() }
    };
    [ce(logits.subject.clone(),subject,0),ce(logits.object.clone(),object,1)]
}

pub fn pointer_loss(logits:&PointerLogits,state:&PointerState,subject:Tensor<3>,object:Tensor<3>,weights:Tensor<3>)->Tensor<1> {
    let [subject,object]=pointer_loss_fields(logits,state,subject,object,weights);
    subject.mean()+object.mean()
}

/// Supervised pointer targets. Build distributions over all matching gold mentions, not a fabricated span.
#[derive(Debug, Clone)]
pub struct PointerTargets {
    pub subject: Tensor<3>,
    pub object: Tensor<3>,
    pub weights: Tensor<3>,
}
impl PointerTargets {
    /// Targets for a training plan whose entity bank contains the annotated candidate mentions.
    /// `supervised` is `[B,M]`: pass the prepared loader's relation weights so unknown pairs stay unknown.
    pub fn from_pairs(plan: &SlotPlan, bank: &PointerBank, supervised: Tensor<2>) -> Self {
        let (b,m,e)=(plan.batch(),plan.slots_per_row(),bank.none+1);
        let device=bank.spans.device();
        let mut subject=vec![0.0;b*m*e]; let mut object=subject.clone();
        for (row,slots) in plan.rows().iter().enumerate() {
            for (k,slot) in slots.iter().enumerate() {
                let first=(0..slot.document).map(|d|plan.document_entity_count(row,d)).sum::<usize>();
                subject[(row*m+k)*e+first+slot.subject]=1.0;
                object[(row*m+k)*e+first+slot.object]=1.0;
            }
        }
        Self { subject:float(subject,[b,m,e],&device), object:float(object,[b,m,e],&device),
            weights:supervised.unsqueeze_dim::<3>(2).expand([b,m,2]) }
    }
}
#[derive(Debug, Clone)]
pub struct PointerTrainingLoss {
    pub total: Tensor<1>, pub relation: Tensor<1>, pub evidence: Tensor<1>, pub pointer: Tensor<1>,
    pub subject: PointerFieldLoss, pub object: PointerFieldLoss,
}
impl AnnotationDenoiser {
    /// Full unrolled pointer-and-label training. Use the same eight-step training default as the annotation
    /// trainer; every intermediate prediction receives supervision and remains differentiable.
    pub fn pointer_training_loss(&self, inputs: crate::training::TrainingInputs<'_>, bank: &PointerBank,
        targets: &PointerTargets, schedule: &DenoiseSchedule, steps: usize,
        pointer_weight: f64, evidence_weight: f64, rng: &mut rand::rngs::StdRng) -> PointerTrainingLoss {
        self.pointer_training_loss_with_policy(inputs,bank,targets,schedule,steps,pointer_weight,evidence_weight,
            rng,&crate::diffusion_scheduler::RefinementPolicy::Fixed)
    }

    pub fn pointer_training_loss_with_policy(&self, inputs: crate::training::TrainingInputs<'_>, bank: &PointerBank,
        targets: &PointerTargets, schedule: &DenoiseSchedule, steps: usize, pointer_weight: f64,
        evidence_weight: f64, rng: &mut rand::rngs::StdRng, policy: &crate::diffusion_scheduler::RefinementPolicy) -> PointerTrainingLoss {
        let schedule=DenoiseSchedule {steps,..*schedule}; self.check_schedule(&schedule);
        let device=bank.spans.device();
        let mut state=SoftState::initial(inputs.plan,inputs.slots,self.labels(),inputs.relation_prior,&device);
        let mut pointers=PointerState::masked(bank);
        let annotation_targets=inputs.targets.sampled_tensors(&device,rng);
        let mut relation=Tensor::zeros([1],&device);let mut evidence=relation.clone();
        let zero_field=|| PointerFieldLoss {numerator:Tensor::zeros([1],&device),mass:Tensor::zeros([1],&device)};
        let mut subject=zero_field();let mut object=zero_field();
        if inputs.slots.slots_per_row==0 {
            return PointerTrainingLoss {total:relation.clone(),pointer:relation.clone(),relation,evidence,subject,object};
        }
        for step in 0..steps {
            let output=self.step_pointer(inputs.pairs,inputs.cache,inputs.slots,&state,&pointers,bank,schedule.slot_chunk);
            relation=relation+crate::training::relation_loss(output.annotations.relation.clone(),&annotation_targets,schedule.temperature);
            evidence=evidence+crate::training::evidence_loss(output.annotations.evidence_start.clone(),output.annotations.evidence_end.clone(),&annotation_targets);
            let [s,o]=pointer_loss_fields(&output.pointers,&pointers,targets.subject.clone(),targets.object.clone(),targets.weights.clone());
            subject.numerator=subject.numerator+s.numerator;
            object.numerator=object.numerator+o.numerator;
            subject.mass=s.mass;object.mass=o.mass;
            if step+1<steps {
                state=crate::diffusion_scheduler::update(&state,&output.annotations,&schedule,policy);
                pointers=pointers.update_with_policy(&output.pointers,&schedule,policy);
            }
        }
        let relation=relation/(steps as f64);let evidence=evidence/(steps as f64);
        subject.numerator=subject.numerator/(steps as f64);
        object.numerator=object.numerator/(steps as f64);
        let pointer=subject.mean()+object.mean();
        let total=relation.clone()+evidence.clone()*evidence_weight+pointer.clone()*pointer_weight;
        PointerTrainingLoss {total,relation,evidence,pointer,subject,object}
    }
}
