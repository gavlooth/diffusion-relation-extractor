//! Rare-spike and fatal-gradient diagnostics never change the training objective or optimizer update.
//! Two nonfatal pre-step bundles are retained; a fatal failure always preserves its own replay state.
use super::*;
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};

const WINDOW: usize = 31;
const MULTIPLIER: f64 = 50.0;
const SNAPSHOTS: usize = 2;

pub(super) struct GradientDiagnostics {
    history: VecDeque<f64>,
    root: PathBuf,
}
impl GradientDiagnostics {
    pub(super) fn new(output: &Path, next_step: usize) -> Result<Self,String> {
        let mut history = VecDeque::with_capacity(WINDOW);
        let path = output.join("metrics.jsonl");
        match File::open(&path) {
            Ok(mut file) => {
                // Read recent bytes at cold start; a leading partial JSON line is intentionally ignored.
                let length = file.metadata().map_err(|e|e.to_string())?.len();
                file.seek(SeekFrom::Start(length.saturating_sub(256*1024))).map_err(|e|e.to_string())?;
                let mut bytes = Vec::with_capacity(length.min(256*1024) as usize);
                file.read_to_end(&mut bytes).map_err(|e|e.to_string())?;
                let mut seen = HashSet::new();
                for line in String::from_utf8_lossy(&bytes).lines().rev() {
                    let Ok(row) = serde_json::from_str::<Value>(line) else {continue;};
                    let Some(step) = row["step"].as_u64() else {continue;};
                    if row["kind"]!="step" || row["phase"]!=2 || step>next_step as u64 || !seen.insert(step) {continue;}
                    if let Some(norm) = row["gradient_norm"].as_f64().filter(|n|n.is_finite() && *n>=0.0) {
                        history.push_front(norm);
                        if history.len()==WINDOW {break;}
                    }
                }
            }
            Err(error) if error.kind()==std::io::ErrorKind::NotFound => {},
            Err(error) => return Err(format!("{}: {error}",path.display())),
        }
        Ok(Self {history,root:output.join("diagnosis")})
    }

    pub(super) fn baseline(&self, norm: f64) -> Option<f64> {
        if self.history.is_empty() || !norm.is_finite() {return None;}
        let mut sorted = [0.0;WINDOW];
        let n = self.history.len();
        for (target,&value) in sorted.iter_mut().zip(&self.history) {*target=value;}
        sorted[..n].sort_unstable_by(f64::total_cmp);
        let median = if n%2==0 {(sorted[n/2-1]+sorted[n/2])*0.5} else {sorted[n/2]};
        (norm>median*MULTIPLIER).then_some(median)
    }

    pub(super) fn record(&mut self,norm:f64) {
        if norm.is_finite() && norm>=0.0 {
            if self.history.len()==WINDOW {self.history.pop_front();}
            self.history.push_back(norm);
        }
    }

    pub(super) fn snapshot_root(&self) -> Option<PathBuf> {
        (0..SNAPSHOTS).map(|i|self.root.join(format!("gradient-spike-{i}")))
            .find(|path|!path.join("latest").is_dir())
    }

    pub(super) fn failure_snapshot_root(&self,step:usize)->PathBuf {
        if let Some(root)=self.snapshot_root() {return root;}
        for suffix in 0usize.. {
            let root=self.root.join(format!("gradient-nonfinite-{step}-{suffix}"));
            if !root.exists() {return root;}
        }
        unreachable!("a finite directory inventory cannot occupy every usize suffix")
    }
}

struct GroupNorms<'a> {
    gradients: &'a GradientsParams,
    path: Vec<String>,
    squares: BTreeMap<String,Tensor<1>>,
}
impl ModuleVisitor for GroupNorms<'_> {
    fn enter_module(&mut self,name:&str,_container:&str) {self.path.push(name.into());}
    fn exit_module(&mut self,_name:&str,_container:&str) {self.path.pop();}
    fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>) {
        if let Some(gradient)=self.gradients.get::<D>(parameter.id) {
            let name=self.path.iter().take(2).cloned().collect::<Vec<_>>().join(".");
            let square=gradient.square().sum();
            let square=match self.squares.remove(&name) {Some(old)=>old+square,None=>square};
            self.squares.insert(name,square);
        }
    }
}

/// All weighted optimized terms of [`JointObjective`]; their sum is the training loss.
/// The first ten are supervised terms. The last two train only refinement actions.
pub(super) const COMPONENTS: [&str; 12] = [
    "baseline", "evidence", "pointer", "mention", "energy",
    "boundary_pair", "fact_output", "duplicate_fact", "same_entity", "joint_nll",
    "refinement_action", "refinement_baseline",
];

/// One reported term of the objective (`"total"` is the training loss itself).
pub(super) fn objective_component(objective: &JointObjective, component: &str) -> Tensor<1> {
    match component {
        "baseline" => objective.baseline.clone(),
        "evidence" => objective.evidence.clone(),
        "pointer" => objective.pointer.clone(),
        "mention" => objective.mention.clone(),
        "energy" => objective.energy.clone(),
        "boundary_pair" => objective.boundary_pair.clone(),
        "fact_output" => objective.fact_output.clone(),
        "duplicate_fact" => objective.duplicate_fact.clone(),
        "same_entity" => objective.same_entity.clone(),
        "joint_nll" => objective.joint_nll.clone(),
        "refinement_action" => objective.refinement_action.clone(),
        "refinement_baseline" => objective.refinement_baseline.clone(),
        "supervised" => COMPONENTS[..10].iter().map(|name|objective_component(objective,name))
            .reduce(|sum,term|sum+term).expect("supervised components"),
        "refinement_total" => objective.refinement_action.clone()+objective.refinement_baseline.clone(),
        "total" => objective.total.clone(),
        other => panic!("unknown objective component {other}"),
    }
}
/// Match the production pre-backward readback, including release of unrelated objective handles.
pub(super) fn replay_objective(objective:JointObjective,component:&str)->Result<(Tensor<1>,f64),String> {
    let loss=objective_component(&objective,component);
    let values=host(Tensor::cat(vec![objective.total.clone().inner(),objective.baseline.inner(),
        objective.evidence.inner(),objective.pointer.inner(),objective.mention.inner(),objective.energy.inner(),
        objective.boundary_pair.inner(),objective.fact_output.inner(),objective.duplicate_fact.inner(),objective.same_entity.inner(),
        objective.joint_nll.inner(),objective.refinement_action.inner(),objective.refinement_baseline.inner(),
        objective.fact_output_soft_f1.inner(),objective.mention_head_bce.inner(),objective.mention_head_byte.inner(),
        objective.joint_round_metrics.inner().reshape([super::JOINT_METRIC_VALUES])],0));
    drop(objective.total);
    if values.iter().any(|value|!value.is_finite()) {return Err(format!("nonfinite objective readback: {values:?}"));}
    let value=match component {
        "total"=>values[0],
        "supervised"=>values[1..11].iter().sum(),
        "refinement_total"=>values[11]+values[12],
        _=>values[1+COMPONENTS.iter().position(|&name|name==component).expect("objective component")],
    };
    Ok((loss,f64::from(value)))
}


pub(super) fn diagnostic_number(value:f64)->Value {
    if value.is_nan() {json!("NaN")}
    else if value==f64::INFINITY {json!("+Infinity")}
    else if value==f64::NEG_INFINITY {json!("-Infinity")}
    else {json!(value)}
}

fn population_moments(values:impl Iterator<Item=f64>)->Value {
    let mut count=0usize;let mut mean=0.0;let mut m2=0.0;
    let mut minimum=f64::INFINITY;let mut maximum=f64::NEG_INFINITY;
    for value in values {
        count+=1;let delta=value-mean;mean+=delta/count as f64;m2+=delta*(value-mean);
        minimum=minimum.min(value);maximum=maximum.max(value);
    }
    if count==0 {return json!({"count":0,"mean":null,"variance":null,"minimum":null,"maximum":null});}
    json!({"count":count,"mean":diagnostic_number(mean),"variance":diagnostic_number(m2/count as f64),
        "minimum":diagnostic_number(minimum),"maximum":diagnostic_number(maximum)})
}

/// Host-only, population (not sample) moments over annotation-known document returns.
/// Unknown documents are absent, not converted into zero-quality observations.
pub(super) fn return_statistics(components:&[dre_relations::refinement_action::ReturnComponents])->Value {
    return_statistics_iter(components.iter())
}

pub(super) fn return_statistics_iter<'a>(components:impl Iterator<Item=&'a dre_relations::refinement_action::ReturnComponents>+Clone)->Value {
    json!({"documents":components.clone().count(),
        "eligible_decisions":components.clone().map(|value|value.eligible_decision_count).sum::<usize>(),
        "quality":population_moments(components.clone().map(|value|value.quality)),
        "cost":population_moments(components.clone().map(|value|value.cost)),
        "penalty":population_moments(components.clone().map(|value|value.penalty)),
        "net":population_moments(components.map(|value|value.net)),
        "variance_semantics":"population over annotation-known logical owners",
        "quality_semantics":"source_known_candidate_quality_surrogate_before_output_projection",
        "cost_units":"dimension_weighted_compute_proxy",
        "cost_semantics":"per_owner_eligible_executed_actions_including_forced_caps"})
}

pub(super) fn return_statistics_by_mode<'a>(components:impl Iterator<Item=(Option<bool>,&'a dre_relations::refinement_action::ReturnComponents)>+Clone)->Value {
    let mut modes=serde_json::Map::new();
    for (name,provided) in [("gold",Some(true)),("predicted",Some(false)),("unknown",None)] {
        modes.insert(name.into(),return_statistics_iter(components.clone()
            .filter(move |(mode,_)|*mode==provided).map(|(_,value)|value)));
    }
    Value::Object(modes)
}

pub(super) fn return_observations(objective:&JointObjective)->Value {
    let documents=objective.refinement_returns.iter().map(|value| {
        let identity=objective.refinement_return_documents.iter()
            .find(|(row,document,_,_,_)|(*row,*document)==value.owner);
        json!({"row":value.owner.0,"document":value.owner.1,
            "source":identity.map(|(_,_,source,_,_)|source),"id":identity.map(|(_,_,_,id,_)|id),
            "provided_entities":identity.map(|(_,_,_,_,provided)|provided),
            "bank_mode":identity.map(|(_,_,_,_,provided)|if *provided {"gold"}else{"predicted"}),
            "quality":value.quality,"cost":value.cost,"penalty":value.penalty,"net":value.net,
            "eligible_decision_count":value.eligible_decision_count})
    }).collect::<Vec<_>>();
    let modes=objective.refinement_returns.iter().map(|value| {
        let mode=objective.refinement_return_documents.iter()
            .find(|(row,document,_,_,_)|(*row,*document)==value.owner).map(|(_,_,_,_,provided)|*provided);
        (mode,value)
    });
    json!({"documents":documents,"statistics":return_statistics(&objective.refinement_returns),
        "statistics_by_mode":return_statistics_by_mode(modes)})
}

/// A norm-budget share, not a decomposition of the total squared gradient norm:
/// component gradients can align or cancel. Also report the actual summed norms.
pub(super) fn supervised_gradient_share(norms:&BTreeMap<String,f64>)->Value {
    let supervised=COMPONENTS[..10].iter().map(|name|norms[*name]).sum::<f64>();
    let action=norms["refinement_action"]+norms["refinement_baseline"];
    let sum=supervised+action;
    let supervised_combined=norms["supervised"];let action_combined=norms["refinement_total"];
    let combined=supervised_combined+action_combined;
    json!({"supervised_component_norm_sum":diagnostic_number(supervised),
        "action_component_norm_sum":diagnostic_number(action),
        "supervised_norm_budget_share":if sum>0.0&&sum.is_finite(){Some(supervised/sum)}else{None},
        "supervised_combined_gradient_norm":diagnostic_number(supervised_combined),
        "action_combined_gradient_norm":diagnostic_number(action_combined),
        "supervised_combined_norm_share":if combined>0.0&&combined.is_finite(){Some(supervised_combined/combined)}else{None},
        "total_gradient_norm":diagnostic_number(norms["total"]),
        "semantics":"norm shares, not squared-gradient attribution; cross-component cancellation is possible"})
}

pub(super) fn loss_values(total:f64,components:[f64;COMPONENTS.len()])->Value {
    let mut values=serde_json::Map::new();values.insert("total".into(),diagnostic_number(total));
    for (&component,value) in COMPONENTS.iter().zip(components) {
        values.insert(component.into(),diagnostic_number(value));
    }
    Value::Object(values)
}

pub(super) fn physical_plans(plans:&[PlannedMicrobatch],rng_seed:u64,step:usize)->Vec<Value> {
    plans.iter().enumerate().map(|(micro,physical)|json!({
        "microbatch":micro,"seed":seed(rng_seed,step,micro),"placement":physical.placement,
        "tokens_per_row":physical.tokens,"queries_per_row":physical.slots_per_row,
        "oversized_document":physical.oversized_document})).collect()
}

pub(super) fn plan_identity(plans:&[Value])->Result<String,String> {
    let bytes=serde_json::to_vec(plans).map_err(|error|error.to_string())?;
    Ok(dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes)))
}

pub(super) fn invalid_probability_snapshot_root(output:&Path,step:usize)->PathBuf {
    let diagnosis=output.join("diagnosis");
    for suffix in 0usize.. {
        let root=diagnosis.join(format!("invalid-probability-{step}-{suffix}"));
        if !root.exists() {return root;}
    }
    unreachable!("a finite directory inventory cannot occupy every usize suffix")
}

/// Preserve only the typed invalid-probability failure; all other validation errors pass unchanged.
pub(super) fn capture_invalid_probability(error:String,capture:impl FnOnce(&str)->Result<PathBuf,String>)->String {
    let prefix=crate::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT;
    if !error.contains(prefix) {return error;}
    match capture(&error) {
        Ok(path)=>format!("{prefix} {error}; exact evaluation checkpoint: {}",path.display()),
        Err(failure)=>format!("{prefix} {error}; evaluation checkpoint capture failed: {failure}"),
    }
}

/// Inspect raw gradient values only on a diagnostic path, with one scalar-count readback.
pub(super) fn nonfinite_parameters(model:&impl Module,gradients:&GradientsParams)->Result<Value,String> {
    struct Visitor<'a> {
        gradients:&'a GradientsParams,path:Vec<String>,metadata:Vec<(String,String,Vec<usize>)>,
        counts:Vec<Tensor<1,Int>>,
    }
    impl ModuleVisitor for Visitor<'_> {
        fn enter_module(&mut self,name:&str,_container:&str) {self.path.push(name.into());}
        fn exit_module(&mut self,_name:&str,_container:&str) {self.path.pop();}
        fn visit_float<const D:usize>(&mut self,parameter:&Param<Tensor<D>>) {
            let Some(gradient)=self.gradients.get::<D>(parameter.id) else {return;};
            self.metadata.push((self.path.join("."),parameter.id.val().to_string(),gradient.dims().to_vec()));
            self.counts.push(gradient.clone().is_nan().int().sum());
            self.counts.push(gradient.is_inf().int().sum());
        }
    }
    let mut visitor=Visitor {gradients,path:Vec::new(),metadata:Vec::new(),counts:Vec::new()};
    model.visit(&mut visitor);
    let checked=visitor.metadata.len();
    let counts=if visitor.counts.is_empty() {Vec::new()}else{
        Tensor::cat(visitor.counts,0).into_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?
    };
    let mut offending=Vec::new();let mut nan_elements=0u64;let mut infinite_elements=0u64;
    for ((path,id,shape),counts) in visitor.metadata.into_iter().zip(counts.chunks_exact(2)) {
        let nan=counts[0] as u64;let infinite=counts[1] as u64;
        nan_elements+=nan;infinite_elements+=infinite;
        if nan+infinite>0 {
            let end=path.match_indices('.').nth(1).map_or(path.len(),|(index,_)|index);
            offending.push(json!({"path":path,"parameter_group":&path[..end],"parameter_id":id,"shape":shape,
                "nan_elements":nan,"infinite_elements":infinite}));
        }
    }
    Ok(json!({"checked_parameters":checked,"nonfinite_parameters":offending,
        "nan_elements":nan_elements,"infinite_elements":infinite_elements}))
}

/// Recompute one attached graph per component and physical microbatch, never reusing a consumed tape.
/// Only one component's gradients stay live; each completed report is flushed before the next forward.
/// The caller either applies its original clipped gradients or aborts, never these diagnostic gradients.
pub(super) fn component_norms(
    model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    plans:&[PlannedMicrobatch],state:&ResumeState,pad:u32,
    recovery:&super::super::production_recovery::AllocationRecovery,device:&Device,metrics:&mut File,
)->Result<Value,String> {
    let hash=super::super::production_recovery::batch_identity(examples);
    let mut report=serde_json::Map::new();
    for &component in &COMPONENTS {
        let mut accumulated=GradientsAccumulator::<RelationExtractor>::new();let mut value=0.0;let mut active=false;
        for (micro,physical) in plans.iter().enumerate() {
            log(metrics,json!({"kind":"gradient_component_begin","step":state.next_step,
                "batch_hash":hash,"component":component,"microbatch":micro}))?;
            recovery.enter(&hash,state.next_step,physical,examples);
            device.seed(seed(state.rng_seed,state.next_step,micro));
            let objective=phase2_objective(model,config,examples,physical,state.next_step,state.rng_seed,state.consumed_tokens,0,pad,examples.len(),device)?;
            let (loss,weighted_loss)=replay_objective(objective,component)?;
            value+=weighted_loss;
            if !loss.is_tracked() {recovery.leave();continue;}
            active=true;
            let fresh=GradientsParams::from_grads(loss.backward(),model);
            super::super::production_recovery::assert_gradient_shapes(model,&fresh);
            accumulated.accumulate(model,fresh);
            let gradients=accumulated.grads();
            recovery.finish_microbatch(model,&gradients);
            accumulated.accumulate(model,gradients);
        }
        let entry=if !active {
            json!({"weighted_loss":diagnostic_number(value),"gradient_norm":0.0,"parameter_groups":{}})
        } else {
            let gradients=accumulated.grads();
            let norm=super::super::training_loop::global_gradient_norm(model,&gradients);
            let nonfinite=if norm.is_finite() {None}else{Some(nonfinite_parameters(model,&gradients)?)};
            let mut groups=GroupNorms {gradients:&gradients,path:Vec::new(),squares:BTreeMap::new()};
            model.visit(&mut groups);
            let groups:BTreeMap<_,_>=groups.squares.into_iter().map(|(name,square)|
                (name,diagnostic_number(f64::from(square.into_scalar::<f32>()).sqrt()))).collect();
            json!({"weighted_loss":diagnostic_number(value),"gradient_norm":diagnostic_number(norm),
                "parameter_groups":groups,"nonfinite_gradients":nonfinite})
        };
        log(metrics,json!({"kind":"gradient_component","step":state.next_step,
            "batch_hash":hash,"component":component,"diagnostics":entry}))?;
        report.insert(component.into(),entry);
    }
    Ok(Value::Object(report))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn median_excludes_current_and_resists_outliers() {
        let mut diagnostic=GradientDiagnostics {history:VecDeque::new(),root:PathBuf::new()};
        assert_eq!(diagnostic.baseline(10000.0),None);
        for norm in [1.0,2.0,3.0,4.0,5.0] {diagnostic.record(norm);}
        assert_eq!(diagnostic.baseline(150.0),None);
        assert_eq!(diagnostic.baseline(151.0),Some(3.0));
        diagnostic.record(10000.0);
        assert_eq!(diagnostic.baseline(176.0),Some(3.5));
        for _ in 0..WINDOW {diagnostic.record(2.0);}
        assert_eq!(diagnostic.history.len(),WINDOW);
        assert_eq!(diagnostic.baseline(101.0),Some(2.0));
    }
    #[test]
    fn resume_history_uses_last_committed_branch_and_ignores_future_rows() {
        let root=std::env::temp_dir().join(format!("dre-gradient-history-{}",std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let rows=[
            json!({"kind":"step","phase":1,"step":1,"gradient_norm":9999.0}),
            json!({"kind":"step","phase":2,"step":2,"gradient_norm":2.0}),
            json!({"kind":"step","phase":2,"step":3,"gradient_norm":3000.0}),
            json!({"kind":"step","phase":2,"step":3,"gradient_norm":4.0}),
            json!({"kind":"step","phase":2,"step":4,"gradient_norm":9999.0}),
        ];
        let text=rows.iter().map(|row|format!("{row}\n")).collect::<String>();
        std::fs::write(root.join("metrics.jsonl"),text).unwrap();
        let diagnostic=GradientDiagnostics::new(&root,3).unwrap();
        assert_eq!(diagnostic.history,VecDeque::from([2.0,4.0]));
        assert_eq!(diagnostic.baseline(151.0),Some(3.0));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn snapshot_inventory_never_overwrites_two_retained_bundles() {
        let root=std::env::temp_dir().join(format!("dre-gradient-inventory-{}",std::process::id()));
        let diagnostic=GradientDiagnostics {history:VecDeque::new(),root:root.clone()};
        let first=diagnostic.snapshot_root().unwrap();
        std::fs::create_dir_all(first.join("latest")).unwrap();
        let second=diagnostic.snapshot_root().unwrap();
        assert_ne!(first,second);
        std::fs::create_dir_all(second.join("latest")).unwrap();
        assert_eq!(diagnostic.snapshot_root(),None);
        assert!(first.join("latest").is_dir());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn exp004_fatal_gradient_snapshot_preserves_existing_spike_evidence_cpu() {
        let root=std::env::temp_dir().join(format!("dre-fatal-gradient-inventory-{}",std::process::id()));
        let diagnostic=GradientDiagnostics {history:VecDeque::new(),root:root.clone()};
        let first=diagnostic.failure_snapshot_root(5267);std::fs::create_dir_all(first.join("latest")).unwrap();
        let second=diagnostic.failure_snapshot_root(5267);std::fs::create_dir_all(second.join("latest")).unwrap();
        assert_ne!(first,second);assert_eq!(diagnostic.snapshot_root(),None);
        let fatal=diagnostic.failure_snapshot_root(5267);std::fs::create_dir_all(fatal.join("latest")).unwrap();
        let next=diagnostic.failure_snapshot_root(5267);
        assert_ne!(fatal,next);assert_ne!(fatal,first);assert_ne!(fatal,second);
        assert!(first.join("latest").is_dir()&&second.join("latest").is_dir()&&fatal.join("latest").is_dir());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn exp004_nonfinite_gradient_report_identifies_exact_parameter_paths_and_counts_cpu() {
        #[derive(Module,Debug)]
        struct Head {weight:Param<Tensor<2>>,bias:Param<Tensor<1>>}
        #[derive(Module,Debug)]
        struct Model {head:Head}
        let device=Device::ndarray();
        let model=Model {head:Head {weight:Param::from_tensor(Tensor::zeros([2,2],&device)),
            bias:Param::from_tensor(Tensor::zeros([2],&device))}};
        let mut gradients=GradientsParams::new();
        gradients.register(model.head.weight.id,Tensor::<2>::from_data(
            TensorData::new(vec![f32::NAN,f32::INFINITY,f32::NEG_INFINITY,2.0],[2,2]),&device));
        gradients.register(model.head.bias.id,Tensor::<1>::from_floats([f32::MAX,1.0],&device));
        let report=nonfinite_parameters(&model,&gradients).unwrap();
        assert_eq!(report["checked_parameters"],2);assert_eq!(report["nan_elements"],1);
        assert_eq!(report["infinite_elements"],2);
        let bad=report["nonfinite_parameters"].as_array().unwrap();assert_eq!(bad.len(),1);
        assert_eq!(bad[0]["path"],"head.weight");assert_eq!(bad[0]["shape"],json!([2,2]));
        assert_eq!(bad[0]["parameter_group"],"head.weight");
        assert_eq!(bad[0]["parameter_id"],model.head.weight.id.val().to_string());
        assert_eq!(bad[0]["nan_elements"],1);assert_eq!(bad[0]["infinite_elements"],2);
        let original=host(gradients.get::<2>(model.head.weight.id).unwrap());
        assert!(original[0].is_nan());assert_eq!(original[1],f32::INFINITY);
        assert_eq!(original[2],f32::NEG_INFINITY);assert_eq!(original[3],2.0);
        let empty=nonfinite_parameters(&model,&GradientsParams::new()).unwrap();
        assert_eq!(empty["checked_parameters"],0);assert_eq!(empty["nonfinite_parameters"],json!([]));
    }

    #[test]
    fn exp004_diagnostic_nonfinite_numbers_never_disappear_as_json_null_cpu() {
        assert_eq!(diagnostic_number(f64::NAN),json!("NaN"));
        assert_eq!(diagnostic_number(f64::INFINITY),json!("+Infinity"));
        assert_eq!(diagnostic_number(f64::NEG_INFINITY),json!("-Infinity"));
        assert_eq!(diagnostic_number(3.5),json!(3.5));
        let mut components=[0.0;COMPONENTS.len()];components[0]=f64::NAN;components[8]=f64::INFINITY;components[9]=f64::NEG_INFINITY;
        let losses=loss_values(2.0,components);
        assert_eq!(losses.as_object().unwrap().len(),1+COMPONENTS.len());assert_eq!(losses["total"],2.0);
        assert_eq!(losses["baseline"],"NaN");assert_eq!(losses["same_entity"],"+Infinity");assert_eq!(losses["pointer"],0.0);
        assert_eq!(losses["joint_nll"],"-Infinity");
    }

    fn objective_component_order_case(device:&Device) {
        let make=|| {
            let mut objective=JointObjective::zero(device,0);
            let fields=[&mut objective.baseline,&mut objective.evidence,&mut objective.pointer,&mut objective.mention,
                &mut objective.energy,&mut objective.boundary_pair,&mut objective.fact_output,&mut objective.duplicate_fact,
                &mut objective.same_entity,&mut objective.joint_nll,&mut objective.refinement_action,&mut objective.refinement_baseline];
            for (index,field) in fields.into_iter().enumerate() {*field=Tensor::full([1],(index+1) as f32,device);}
            objective.total=Tensor::full([1],(COMPONENTS.len()*(COMPONENTS.len()+1)/2) as f32,device);
            objective
        };
        for (index,component) in COMPONENTS.into_iter().enumerate() {
            let (loss,value)=replay_objective(make(),component).unwrap();
            assert_eq!(value,(index+1) as f64,"reported loss must match the selected gradient component");
            assert_eq!(host(loss),vec![(index+1) as f32]);
        }
        let (loss,value)=replay_objective(make(),"supervised").unwrap();
        assert_eq!(value,55.0);assert_eq!(host(loss),vec![55.0]);
        let (loss,value)=replay_objective(make(),"refinement_total").unwrap();
        assert_eq!(value,23.0);assert_eq!(host(loss),vec![23.0]);
        let mut invalid=make();invalid.joint_nll=Tensor::full([1],f32::NAN,device);
        assert!(replay_objective(invalid,"total").is_err(),"a nonfinite joint NLL must fail even if total happens to be finite");
        let mut invalid=make();invalid.refinement_baseline=Tensor::full([1],f32::NAN,device);
        assert!(replay_objective(invalid,"total").is_err(),"nonfinite refinement baselines must fail replay readback");
    }

    #[test]
    fn joint_nll_diagnostic_order_and_nonfinite_readback_cpu() {
        objective_component_order_case(&Device::ndarray());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn joint_nll_diagnostic_order_and_nonfinite_readback_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        objective_component_order_case(&dre_core::gpu_device());
    }

    #[test]
    fn exp004_invalid_probability_capture_is_narrow_and_always_terminal_cpu() {
        let ordinary="validation data file is missing".to_owned();
        assert_eq!(capture_invalid_probability(ordinary.clone(),|_|panic!("unrelated errors must not create captures")),ordinary);
        let prefix=crate::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT;
        let typed=format!("ProvidedEntities/doc: {prefix} output: confidence 1.0684011 is not in [0, 1]");
        let calls=std::cell::Cell::new(0);
        let result=capture_invalid_probability(typed.clone(),|reason| {
            calls.set(calls.get()+1);assert_eq!(reason,typed);
            Ok(PathBuf::from("diagnosis/exact-evaluation/latest"))
        });
        assert_eq!(calls.get(),1);assert!(result.starts_with(prefix));
        assert!(result.contains("1.0684011")&&result.contains("exact-evaluation/latest"));
        let failed=capture_invalid_probability(typed,|_|Err("disk write failed".into()));
        assert!(failed.starts_with(prefix)&&failed.contains("disk write failed"));
    }

    #[test]
    fn exp004_invalid_probability_snapshot_never_overwrites_an_earlier_capture_cpu() {
        let output=std::env::temp_dir().join(format!("dre-invalid-probability-capture-{}",std::process::id()));
        let first=invalid_probability_snapshot_root(&output,5300);std::fs::create_dir_all(first.join("latest")).unwrap();
        std::fs::write(first.join("evidence"),b"keep").unwrap();
        let second=invalid_probability_snapshot_root(&output,5300);
        assert_ne!(first,second);assert!(!second.exists());assert_eq!(std::fs::read(first.join("evidence")).unwrap(),b"keep");
        std::fs::remove_dir_all(output).unwrap();
    }

    #[test]
    fn action_return_observations_keep_owner_identity_and_population_variance_cpu() {
        use dre_relations::refinement_action::ReturnComponents;
        let mut objective=JointObjective::zero(&Device::ndarray(),0);
        objective.refinement_returns=vec![
            ReturnComponents {owner:(2,1),quality:0.0,cost:1.0,penalty:0.01,net:-0.01,eligible_decision_count:2},
            ReturnComponents {owner:(0,3),quality:1.0,cost:3.0,penalty:0.03,net:0.97,eligible_decision_count:3}];
        objective.refinement_return_documents=vec![(0,3,"second-source".into(),"second-id".into(),true),
            (2,1,"first-source".into(),"first-id".into(),false)];
        let observations=return_observations(&objective);
        assert_eq!(observations["documents"][0]["source"],"first-source");
        assert_eq!(observations["documents"][0]["id"],"first-id");
        assert_eq!(observations["documents"][1]["source"],"second-source");
        assert_eq!(observations["documents"][0]["bank_mode"],"predicted");
        assert_eq!(observations["documents"][1]["bank_mode"],"gold");
        assert_eq!(observations["statistics_by_mode"]["predicted"]["quality"]["mean"],0.0);
        assert_eq!(observations["statistics_by_mode"]["predicted"]["quality"]["variance"],0.0);
        assert_eq!(observations["statistics_by_mode"]["gold"]["quality"]["mean"],1.0);
        assert_eq!(observations["statistics_by_mode"]["gold"]["quality"]["variance"],0.0);
        assert_eq!(observations["statistics_by_mode"]["unknown"]["documents"],0);
        let stats=&observations["statistics"];
        assert_eq!(stats["documents"],2);assert_eq!(stats["eligible_decisions"],5);
        assert_eq!(stats["quality"]["mean"],0.5);assert_eq!(stats["quality"]["variance"],0.25);
        assert_eq!(stats["cost"]["mean"],2.0);assert_eq!(stats["cost"]["variance"],1.0);
        assert!((stats["penalty"]["variance"].as_f64().unwrap()-0.0001).abs()<1e-15);
        assert!((stats["net"]["mean"].as_f64().unwrap()-0.48).abs()<1e-15);
        assert!((stats["net"]["variance"].as_f64().unwrap()-0.2401).abs()<1e-15);
        let empty=return_statistics(&[]);
        assert_eq!(empty["documents"],0);assert!(empty["quality"]["variance"].is_null());
    }

    #[test]
    fn action_gradient_share_reports_norm_budget_and_combined_norms_separately_cpu() {
        let mut norms=COMPONENTS.into_iter().map(|name|(name.to_string(),1.0)).collect::<BTreeMap<_,_>>();
        norms.insert("refinement_action".into(),2.0);norms.insert("refinement_baseline".into(),3.0);
        norms.insert("supervised".into(),4.0);norms.insert("refinement_total".into(),5.0);
        norms.insert("total".into(),6.0);
        let report=supervised_gradient_share(&norms);
        assert_eq!(report["supervised_component_norm_sum"],10.0);
        assert_eq!(report["action_component_norm_sum"],5.0);
        assert_eq!(report["supervised_norm_budget_share"],10.0/15.0);
        assert_eq!(report["supervised_combined_gradient_norm"],4.0);
        assert_eq!(report["action_combined_gradient_norm"],5.0);
        assert_eq!(report["supervised_combined_norm_share"],4.0/9.0);
        assert_eq!(report["total_gradient_norm"],6.0);
    }
}
