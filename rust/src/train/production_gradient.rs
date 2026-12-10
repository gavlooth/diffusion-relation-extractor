//! Numerically stable gradient norm and clipping for the current production model.
use burn::module::{Module,ModuleVisitor,Param};
use burn::optim::GradientsParams;
use burn::prelude::*;

struct SquaredNorm<'a> { grads:&'a GradientsParams,total:Option<Tensor<1>>,scale:Option<f64> }
impl ModuleVisitor for SquaredNorm<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.get::<D>(param.id) {
            let grad=if let Some(scale)=self.scale {grad.div_scalar(scale)}else{grad};
            let squared=grad.square().sum();
            self.total=Some(match self.total.take(){Some(total)=>total+squared,None=>squared});
        }
    }
}
struct MaximumGradient<'a> { grads:&'a GradientsParams,maximum:Option<Tensor<1>> }
impl ModuleVisitor for MaximumGradient<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.get::<D>(param.id) {
            let value=grad.abs().max();
            self.maximum=Some(match self.maximum.take(){Some(maximum)=>maximum.max_pair(value),None=>value});
        }
    }
}
pub fn global_gradient_norm(model:&impl Module,grads:&GradientsParams)->f64 {
    let mut norm=SquaredNorm{grads,total:None,scale:None};model.visit(&mut norm);
    let norm=norm.total.map_or(0.0,|total|f64::from(dre_core::profile::host_readback("gradient_norm.squared_sum",||total.into_scalar::<f32>())).sqrt());
    if !norm.is_infinite(){return norm;}
    let mut maximum=MaximumGradient{grads,maximum:None};model.visit(&mut maximum);
    let maximum=maximum.maximum.map_or(0.0,|value|f64::from(dre_core::profile::host_readback("gradient_norm.maximum",||value.into_scalar::<f32>())));
    if !maximum.is_finite()||maximum==0.0{return norm;}
    let mut scaled=SquaredNorm{grads,total:None,scale:Some(maximum)};model.visit(&mut scaled);
    maximum*scaled.total.map_or(0.0,|total|f64::from(dre_core::profile::host_readback("gradient_norm.scaled_sum",||total.into_scalar::<f32>())).sqrt())
}
/// Pre-clip gradient norm of each parameter group (module path to depth two, e.g.
/// `denoiser.graph`), intrinsic circuit adjoints included as in the global norm: one
/// accumulated squared sum per group and one readback per update.
pub fn group_gradient_norms(model:&impl Module,grads:&GradientsParams)->std::collections::BTreeMap<String,f64> {
    group_and_global_gradient_norms(model,grads).0
}
/// Compute per-group gradient norms and the global gradient norm in one parameter traversal and
/// one host readback (falling back to scaled sum only on f32 overflow).
pub fn group_and_global_gradient_norms(model:&impl Module,grads:&GradientsParams)
    ->(std::collections::BTreeMap<String,f64>,f64) {
    struct Groups<'a> { grads:&'a GradientsParams,path:Vec<String>,names:Vec<String>,sums:Vec<Tensor<1>> }
    impl ModuleVisitor for Groups<'_> {
        fn enter_module(&mut self,name:&str,_kind:&str) { self.path.push(name.into()); }
        fn exit_module(&mut self,_name:&str,_kind:&str) { self.path.pop(); }
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            let Some(grad)=self.grads.get::<D>(param.id) else {return};
            let name=self.path.iter().take(2).cloned().collect::<Vec<_>>().join(".");
            let squared=grad.square().sum();
            match self.names.iter().position(|known|*known==name) {
                Some(index)=>self.sums[index]=self.sums[index].clone()+squared,
                None=>{self.names.push(name);self.sums.push(squared);}
            }
        }
    }
    let mut groups=Groups{grads,path:Vec::new(),names:Vec::new(),sums:Vec::new()};model.visit(&mut groups);
    if groups.sums.is_empty() {return (Default::default(),0.0);}
    let values=dre_core::profile::host_readback("gradient_norm.groups",||Tensor::cat(groups.sums,0).into_data())
        .try_to_vec::<f32>().expect("group gradient norm readback");
    let mut total_sq=0.0f64;
    let mut map=std::collections::BTreeMap::new();
    for (name,value) in groups.names.into_iter().zip(values) {
        let sq=f64::from(value);
        total_sq+=sq;
        map.insert(name,sq.sqrt());
    }
    let global=if total_sq.is_infinite() { global_gradient_norm(model,grads) } else { total_sq.sqrt() };
    (map,global)
}
struct ScaleGradients<'a> { grads:&'a mut GradientsParams,scale:f64 }
impl ModuleVisitor for ScaleGradients<'_> {
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
        if let Some(grad)=self.grads.remove::<D>(param.id) {
            self.grads.register(param.id,grad.mul_scalar(self.scale));
        }
    }
}
/// Scale clipping applies to a gradient of pre-clip norm `norm`: one within `max_norm`.
pub fn clip_scale(norm:f64,max_norm:f64)->f64 { if norm.is_finite()&&norm>max_norm {max_norm/norm} else {1.0} }
pub fn clip_gradients(model:&impl Module,mut grads:GradientsParams,max_norm:f64)
    ->(GradientsParams,f64) {
    let norm=global_gradient_norm(model,&grads);
    let scale=clip_scale(norm,max_norm);
    if scale<1.0 {model.visit(&mut ScaleGradients{grads:&mut grads,scale});}
    (grads,norm)
}

/// The network group's global clip (plan §A3.3): the chain's intrinsic ω (ρ, W) leave the
/// AdamW inventory first, as Eq.(9) consumes their unclipped flows; `unclipped` (the soft-mask
/// scalars, κ and the gate head) stay out of the norm and keep their gradient. Under Adam a
/// parameter's step does not depend on its gradient's scale until the gradient falls to Adam's ε,
/// which a global clip scale of 1e-3 does to the scalars (2026-11-20, run-1). Returns the clipped
/// gradients, the network's pre-clip norm and the norm of the unclipped gradients; the update
/// requires both finite, so a non-finite gate, soft-mask or κ gradient never reaches AdamW or a save.
/// Same as `clip_neural_gradients`, also returning per-group pre-clip norms (including intrinsic
/// circuit adjoints) from a single parameter traversal and a single device readback.
pub fn clip_neural_gradients_with_group_norms(model:&impl Module,circuit:&dre_relations::chain_circuit::ChainCircuit,
    mut grads:GradientsParams,max_norm:f64,unclipped:&[burn::module::ParamId])
    ->(GradientsParams,std::collections::BTreeMap<String,f64>,f64,f64) {
    struct PartitionNorms<'a> {
        grads:&'a GradientsParams,
        circuit_ids:[burn::module::ParamId;2],
        unclipped:&'a [burn::module::ParamId],
        path:Vec<String>,
        names:Vec<String>,
        group_sums:Vec<Tensor<1>>,
        neural_sum:Option<Tensor<1>>,
        held_sum:Option<Tensor<1>>,
    }
    impl ModuleVisitor for PartitionNorms<'_> {
        fn enter_module(&mut self,name:&str,_kind:&str) { self.path.push(name.into()); }
        fn exit_module(&mut self,_name:&str,_kind:&str) { self.path.pop(); }
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            let Some(grad)=self.grads.get::<D>(param.id) else {return};
            let name=self.path.iter().take(2).cloned().collect::<Vec<_>>().join(".");
            let squared=grad.square().sum();
            match self.names.iter().position(|known|*known==name) {
                Some(index)=>self.group_sums[index]=self.group_sums[index].clone()+squared.clone(),
                None=>{self.names.push(name);self.group_sums.push(squared.clone());}
            }
            if self.circuit_ids.contains(&param.id) { return; }
            if self.unclipped.contains(&param.id) {
                self.held_sum=Some(match self.held_sum.take(){Some(t)=>t+squared,None=>squared});
            } else {
                self.neural_sum=Some(match self.neural_sum.take(){Some(t)=>t+squared,None=>squared});
            }
        }
    }
    let mut visitor=PartitionNorms{
        grads:&grads,circuit_ids:[circuit.initial.id,circuit.transition.id],unclipped,
        path:Vec::new(),names:Vec::new(),group_sums:Vec::new(),neural_sum:None,held_sum:None,
    };
    model.visit(&mut visitor);
    let group_count=visitor.group_sums.len();
    let has_neural=visitor.neural_sum.is_some();
    let has_held=visitor.held_sum.is_some();
    let mut packed=visitor.group_sums;
    if let Some(neural)=visitor.neural_sum { packed.push(neural); }
    if let Some(held)=visitor.held_sum { packed.push(held); }
    let values=if packed.is_empty() {
        Vec::new()
    } else {
        dre_core::profile::host_readback("gradient_norm.groups_and_clip",||Tensor::cat(packed,0).into_data())
            .try_to_vec::<f32>().expect("fused gradient norm readback")
    };
    let group_norms:std::collections::BTreeMap<String,f64>=visitor.names.into_iter()
        .zip(values[..group_count].iter().copied())
        .map(|(name,sq)|(name,f64::from(sq).sqrt())).collect();
    let mut idx=group_count;
    let mut norm=if has_neural { let v=f64::from(values[idx]).sqrt(); idx+=1; v } else { 0.0 };
    let mut held_norm=if has_held { f64::from(values[idx]).sqrt() } else { 0.0 };
    grads.remove::<1>(circuit.initial.id);grads.remove::<3>(circuit.transition.id);
    // Overflow fallback matches `clip_neural_gradients` exactly without touching the common fast path.
    if norm.is_infinite() || held_norm.is_infinite() {
        let (grads,exact_norm,exact_held)=clip_neural_gradients(model,circuit,grads,max_norm,unclipped);
        norm=exact_norm;held_norm=exact_held;
        return (grads,group_norms,norm,held_norm);
    }
    let scale=clip_scale(norm,max_norm);
    if scale<1.0 {
        struct ScaleClipped<'a> { grads:&'a mut GradientsParams,unclipped:&'a [burn::module::ParamId],scale:f64 }
        impl ModuleVisitor for ScaleClipped<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                if !self.unclipped.contains(&param.id) {
                    if let Some(grad)=self.grads.remove::<D>(param.id) {
                        self.grads.register(param.id,grad.mul_scalar(self.scale));
                    }
                }
            }
        }
        model.visit(&mut ScaleClipped{grads:&mut grads,unclipped,scale});
    }
    (grads,group_norms,norm,held_norm)
}

pub fn clip_neural_gradients(model:&impl Module,circuit:&dre_relations::chain_circuit::ChainCircuit,
    mut grads:GradientsParams,max_norm:f64,unclipped:&[burn::module::ParamId])
    ->(GradientsParams,f64,f64) {
    grads.remove::<1>(circuit.initial.id);grads.remove::<3>(circuit.transition.id);
    struct Hold<'a> { grads:&'a mut GradientsParams,ids:&'a [burn::module::ParamId],held:GradientsParams }
    impl ModuleVisitor for Hold<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if self.ids.contains(&param.id) { if let Some(grad)=self.grads.remove::<D>(param.id) {self.held.register(param.id,grad);} }
        }
    }
    let mut hold=Hold{grads:&mut grads,ids:unclipped,held:GradientsParams::new()};model.visit(&mut hold);
    let held=hold.held;
    let held_norm=global_gradient_norm(model,&held);
    let (mut grads,norm)=clip_gradients(model,grads,max_norm);
    struct Restore<'a> { grads:&'a mut GradientsParams,held:GradientsParams }
    impl ModuleVisitor for Restore<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if let Some(grad)=self.held.remove::<D>(param.id) {self.grads.register(param.id,grad);}
        }
    }
    model.visit(&mut Restore{grads:&mut grads,held});
    (grads,norm,held_norm)
}

/// Keep only the gradients of `keep` (the circuit-first phase trains the leaf projections only).
pub fn retain_gradients(model:&impl Module,mut grads:GradientsParams,keep:&[burn::module::ParamId])->GradientsParams {
    struct Retain<'a> { grads:&'a mut GradientsParams,keep:&'a [burn::module::ParamId] }
    impl ModuleVisitor for Retain<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if !self.keep.contains(&param.id) {self.grads.remove::<D>(param.id);}
        }
    }
    model.visit(&mut Retain{grads:&mut grads,keep});
    grads
}

/// Failure-only attribution; never read back parameter-sized gradient buffers.
pub fn report_nonfinite_gradients(model:&impl Module,grads:&GradientsParams) {
    struct Health<'a> { grads:&'a GradientsParams,path:Vec<String> }
    impl ModuleVisitor for Health<'_> {
        fn enter_module(&mut self,name:&str,_kind:&str) { self.path.push(name.into()); }
        fn exit_module(&mut self,_name:&str,_kind:&str) { self.path.pop(); }
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if let Some(grad)=self.grads.get::<D>(param.id) {
                let shape=grad.dims();
                let nan=grad.clone().not_equal(grad.clone());
                let infinite=grad.clone().abs().equal_elem(f32::INFINITY);
                let invalid=nan.clone().bool_or(infinite.clone());
                let stats=Tensor::cat(vec![nan.float().sum(),infinite.float().sum(),
                    grad.mask_fill(invalid,0.0).abs().max()],0);
                let values=stats.into_data().to_vec::<f32>().expect("gradient health readback");
                if values[0]>0.0||values[1]>0.0 {
                    eprintln!("nonfinite_gradient parameter={} id={} shape={shape:?} nan={} infinite={} finite_max_abs={}",
                        self.path.join("."),param.id.val(),values[0],values[1],values[2]);
                }
            }
        }
    }
    model.visit(&mut Health{grads,path:Vec::new()});
}

#[cfg(test)]
pub fn fixture_tokenizer_config()->std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/dre-text/tests/fixtures/fixture_unigram_4099.json")
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::optim::AdamWConfig;
    use dre_relations::chain_circuit::{CHAIN_FIELDS,ChainCircuit,ChainCircuitConfig};
    #[derive(Module,Debug)]
    struct Witness {circuit:ChainCircuit,neural:Param<Tensor<1>>,other:Param<Tensor<1>>}
    fn witness(device:&Device)->Witness {
        Witness{circuit:ChainCircuitConfig::new(2).with_states(2).with_gate_groups(1).init(device),
            neural:Param::from_tensor(Tensor::from_floats([1.0],device)),other:Param::from_tensor(Tensor::from_floats([1.0],device))}
    }
    fn first_edge_gradient(value:f32,device:&Device)->Tensor<3> {
        let mut edges=[[[0.0;2];2];CHAIN_FIELDS];
        edges[0][0][0]=value;
        Tensor::from_floats(edges,device)
    }

    /// The intrinsic ω (ρ, W) leave the AdamW inventory and the clip norm: Eq.(9) reads
    /// their flows unclipped; the network's clip and Adam step see only the network.
    #[test]
    fn intrinsic_gradients_never_enter_the_clip_or_adam_cpu(){
        let plain=Device::ndarray();let device=plain.clone().autodiff();
        let model=witness(&device);
        let (initial,transition,neural)=(model.circuit.initial.id,model.circuit.transition.id,model.neural.id);
        let initial_before=model.circuit.initial.val().inner().into_data();
        let transition_before=model.circuit.transition.val().inner().into_data();
        let mut gradients=GradientsParams::new();
        gradients.register(initial,Tensor::<1>::from_floats([3.0,0.0],&plain));
        gradients.register(transition,first_edge_gradient(12.0,&plain));
        gradients.register(neural,Tensor::<1>::from_floats([4.0],&plain));
        gradients.register(model.other.id,Tensor::<1>::from_floats([3.0],&plain));
        let (gradients,norm,_)=clip_neural_gradients(&model,&model.circuit,gradients,1.0,&[]);
        assert_eq!(norm,5.0);
        assert!(gradients.get::<1>(initial).is_none());assert!(gradients.get::<3>(transition).is_none());
        let actual=gradients.get::<1>(neural).unwrap().into_scalar::<f32>();
        assert!((actual-4.0/5.0).abs()<1e-7);
        let mut reference_gradients=GradientsParams::new();
        reference_gradients.register(neural,Tensor::<1>::from_floats([4.0f32/5.0],&plain));
        reference_gradients.register(model.other.id,Tensor::<1>::from_floats([3.0f32/5.0],&plain));
        let mut optimizer=AdamWConfig::new().init();
        let mut reference_optimizer=AdamWConfig::new().init();
        let expected=reference_optimizer.step(0.001,model.clone(),reference_gradients);
        let updated=optimizer.step(0.001,model,gradients);
        assert_eq!(updated.circuit.initial.val().inner().into_data(),initial_before);
        assert_eq!(updated.circuit.transition.val().inner().into_data(),transition_before);
        assert_eq!(updated.neural.val().inner().into_data(),expected.neural.val().inner().into_data());
        let record=burn::store::burn_pack::Reader::from_bytes(optimizer.into_bytes().unwrap()).unwrap();
        assert!(!record.metadata().contains_key(&initial.val().to_string()));
        assert!(!record.metadata().contains_key(&transition.val().to_string()));
        assert!(record.metadata().contains_key(&neural.val().to_string()));
    }

    /// Unclipped parameters neither enter the norm nor take the clip scale.
    #[test]
    fn unclipped_parameters_keep_their_gradient_outside_the_norm_cpu(){
        let plain=Device::ndarray();let device=plain.clone().autodiff();
        let model=witness(&device);
        let mut gradients=GradientsParams::new();
        gradients.register(model.circuit.transition.id,first_edge_gradient(4.0,&plain));
        gradients.register(model.neural.id,Tensor::<1>::from_floats([100.0],&plain));
        gradients.register(model.other.id,Tensor::<1>::from_floats([5.0],&plain));
        let (gradients,norm,held_norm)=clip_neural_gradients(&model,&model.circuit,gradients,1.0,&[model.neural.id]);
        assert_eq!((norm,held_norm),(5.0,100.0));
        assert_eq!(gradients.get::<1>(model.neural.id).unwrap().into_scalar::<f32>(),100.0);
        assert!((gradients.get::<1>(model.other.id).unwrap().into_scalar::<f32>()-1.0).abs()<1e-6);
    }

    /// A NaN or infinite unclipped gradient leaves the network norm finite and shows in the
    /// unclipped norm, which the update checks before AdamW.
    #[test]
    fn nonfinite_unclipped_gradients_show_in_their_own_norm_cpu(){
        let plain=Device::ndarray();let device=plain.clone().autodiff();
        let model=witness(&device);
        for bad in [f32::NAN,f32::INFINITY] {
            let mut gradients=GradientsParams::new();
            gradients.register(model.neural.id,Tensor::<1>::from_floats([bad],&plain));
            gradients.register(model.other.id,Tensor::<1>::from_floats([5.0],&plain));
            let (_,norm,held_norm)=clip_neural_gradients(&model,&model.circuit,gradients,1.0,&[model.neural.id]);
            assert_eq!(norm,5.0);assert!(!held_norm.is_finite(),"{bad}: {held_norm}");
        }
    }

    /// Group norms partition the global norm: the circuit group holds its intrinsic adjoints.
    #[test]
    fn group_gradient_norms_partition_the_global_norm_cpu(){
        let plain=Device::ndarray();let device=plain.clone().autodiff();
        let model=witness(&device);
        let mut gradients=GradientsParams::new();
        gradients.register(model.circuit.initial.id,Tensor::<1>::from_floats([3.0,0.0],&plain));
        gradients.register(model.circuit.transition.id,first_edge_gradient(12.0,&plain));
        gradients.register(model.neural.id,Tensor::<1>::from_floats([4.0],&plain));
        let groups=group_gradient_norms(&model,&gradients);
        let total=groups.values().map(|norm|norm*norm).sum::<f64>().sqrt();
        assert!((total-global_gradient_norm(&model,&gradients)).abs()<1e-5,"{groups:?}");
        let circuit=groups.iter().filter(|(name,_)|name.starts_with("circuit")).map(|(_,norm)|norm*norm).sum::<f64>();
        assert!((circuit-153.0).abs()<1e-3,"{groups:?}");
        assert!(groups.keys().all(|name|name.split('.').count()<=2),"{groups:?}");
    }

    /// Fused group norms + neural clip matches separate `group_gradient_norms` + `clip_neural_gradients`.
    #[test]
    fn fused_clip_neural_gradients_with_group_norms_matches_separate_calls_cpu(){
        let plain=Device::ndarray();let device=plain.clone().autodiff();
        let model=witness(&device);
        let build=||{
            let mut g=GradientsParams::new();
            g.register(model.circuit.initial.id,Tensor::<1>::from_floats([3.0,0.0],&plain));
            g.register(model.circuit.transition.id,first_edge_gradient(4.0,&plain));
            g.register(model.neural.id,Tensor::<1>::from_floats([100.0],&plain));
            g.register(model.other.id,Tensor::<1>::from_floats([5.0],&plain));
            g
        };
        let unclipped=[model.neural.id];
        let g1=build();
        let ref_groups=group_gradient_norms(&model,&g1);
        let (ref_clipped,ref_norm,ref_held)=clip_neural_gradients(&model,&model.circuit,g1,1.0,&unclipped);
        let (fused_clipped,fused_groups,fused_norm,fused_held)=clip_neural_gradients_with_group_norms(&model,&model.circuit,build(),1.0,&unclipped);
        assert_eq!(fused_groups,ref_groups);
        assert!((fused_norm-ref_norm).abs()<1e-6);
        assert!((fused_held-ref_held).abs()<1e-6);
        assert!(fused_clipped.get::<1>(model.circuit.initial.id).is_none());
        assert!(fused_clipped.get::<3>(model.circuit.transition.id).is_none());
        assert_eq!(fused_clipped.get::<1>(model.neural.id).unwrap().into_scalar::<f32>(),ref_clipped.get::<1>(model.neural.id).unwrap().into_scalar::<f32>());
        assert!((fused_clipped.get::<1>(model.other.id).unwrap().into_scalar::<f32>()-ref_clipped.get::<1>(model.other.id).unwrap().into_scalar::<f32>()).abs()<1e-6);
    }
}
