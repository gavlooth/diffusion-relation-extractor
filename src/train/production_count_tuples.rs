//! Exact single-slot tuple queries under the H049 count node. Count-specific parameters
//! remain observed-event-only; shared neural parameters and intrinsic flows differentiate
//! the same normalized law used by extraction, including all other materialised slots.
use super::*;

pub(crate) struct TupleScorer<'a> {
    pub step:&'a dre_relations::TripletStep,
    context:&'a SourcePointerContext,
    pub inputs:Vec<Vec<CountInputs>>,
    locations:Vec<Option<(usize,usize,usize)>>,
    owners:Vec<Vec<Vec<usize>>>,
}
pub(crate) struct TupleQuery<'a> {
    scorer:&'a TupleScorer<'a>,
    pub nll:Tensor<1>,
    events:JointGoldEvents,
    bytes:Vec<Vec<[usize;4]>>,
    targets:Vec<(usize,usize,usize)>,
    laws:Vec<CountEvent>,
}
impl<'a> TupleScorer<'a> {
    pub fn new(step:&'a dre_relations::TripletStep,context:&'a SourcePointerContext,inputs:Vec<Vec<CountInputs>>,
        reference:&FieldReference,logical_ids:&[usize])->Self {
        let mut owners=inputs.iter().map(|row|row.iter().map(|_|Vec::new()).collect::<Vec<_>>()).collect::<Vec<_>>();
        let locations=logical_ids.iter().enumerate().map(|(owner,&slot)|reference.owner_document(owner).map(|(row,document)|{
            let list=&mut owners[row][document];assert_eq!(list.len(),slot);list.push(owner);(row,document,slot)
        })).collect();
        Self{step,context,inputs,locations,owners}
    }
    pub fn query(&'a self,owners:&Tensor<1,Int>,relations:&Tensor<1,Int>,spans:&Tensor<2,Int>)->Result<TupleQuery<'a>,String>{
        let n=owners.dims()[0];let device=self.step.hidden.device();
        let read=|value:Tensor<2,Int>|value.inner().to_data().try_to_vec_as::<i64>().map_err(|error|format!("count tuple metadata: {error:?}"));
        let rows=read(Tensor::cat(vec![owners.clone().cast(burn::tensor::IntDType::I64).reshape([n,1]),
            relations.clone().cast(burn::tensor::IntDType::I64).reshape([n,1]),spans.clone()],1))?;
        let mut raw=RawEvents::default();let mut targets=Vec::with_capacity(n);
        for row in rows.chunks_exact(6) {
            let owner=usize::try_from(row[0]).map_err(|_|"negative count tuple owner")?;
            let (batch,document,slot)=self.locations.get(owner).copied().flatten().ok_or("count tuple addresses padding")?;
            let mut coordinates=[0;4];
            for (target,&value) in coordinates.iter_mut().zip(&row[2..]){
                *target=usize::try_from(value).map_err(|_|"negative raw boundary")?;
            }
            let subjects=self.context.span_endpoints(batch,document,coordinates[0],coordinates[1]);
            let objects=self.context.span_endpoints(batch,document,coordinates[2],coordinates[3]);
            let mut alternatives=Vec::with_capacity(subjects.len()*objects.len());
            for subject in &subjects {for object in &objects {
                let endpoints=[subject[0],subject[1],object[0],object[1]];
                alternatives.push(RawAlternative{tokens:[row[1] as usize,endpoints[0].token,endpoints[1].token,endpoints[2].token,endpoints[3].token],
                    bytes:endpoints.map(|endpoint|endpoint.byte_offset)});
            }}
            if alternatives.is_empty(){return Err("retained count tuple has no source alias".into());}
            raw.push(owner,&alternatives,false);targets.push((batch,document,slot));
        }
        let events=raw.tensors(&device);let roots=self.step.prepared().root_states();
        let factors=self.step.count_raw_event_factors(&events,&raw.bytes);
        let values=host_rows(host(factors.clone().inner()),roots);
        let laws=targets.iter().enumerate().map(|(group,&(row,document,slot))|{
            let input=&self.inputs[row][document];
            let mut prefix=(0..slot).map(|i|input.positive.get(i).cloned().unwrap_or_else(||vec![0.0;roots])).collect::<Vec<_>>();
            prefix.push(values[group].clone());CountEvent{min:slot+1,max:input.capacity(),prefix}
        }).collect::<Vec<_>>();
        // Each row has an independent linear surrogate; subsequent complement/reduction
        // operations supply their actual chain-rule coefficient to both AD and Eq.(9).
        let prepared=self.step.prepared();let (positive,empty)=prepared.count_slot_masses();
        let root=prepared.root_log_prior();let documents=root.dims()[1];
        let mut surrogates=Surrogates::new(n,roots);
        for (group,(&(row,document,slot),law)) in targets.iter().zip(&laws).enumerate(){
            let input=&self.inputs[row][document];
            let value=-input.event_log_probability(law);
            surrogates.roots.push((row*documents+document) as i32);surrogates.values.push(value as f32);
            // An impossible tuple is the constant +∞: its coefficients stay zero.
            if value==f64::INFINITY {continue;}
            if !value.is_finite(){return Err("retained count tuple has nonfinite probability".into());}
            let gradient=input.event_gradient(law);
            for z in 0..roots {
                surrogates.root[group*roots+z]=gradient.root[z] as f32;surrogates.factor[group*roots+z]=gradient.prefix[slot][z] as f32;
            }
            for (i,&owner) in self.owners[row][document][..input.materialised()].iter().enumerate(){
                for z in 0..roots{
                    let mut p=gradient.positive[i][z] as f32;if i<slot {p+=gradient.prefix[i][z] as f32;}
                    surrogates.groups.push(group as i32);surrogates.cells.push((owner*roots+z) as i32);
                    surrogates.positive.push(p);surrogates.empty.push(gradient.empty[i][z] as f32);
                }
            }
        }
        let nll=surrogates.nll(root,factors,positive,empty,&device);
        Ok(TupleQuery{scorer:self,nll,events,bytes:raw.bytes,targets,laws})
    }
}

/// The tuples' linear surrogates, one graph for all of them: tuple g's NLL is its host value with
/// the gradient of
///   Σ_z root[g,z]·r[roots_g,z] + Σ_z factor[g,z]·f[g,z] + Σ_{cells of g} positive·P[cell] + empty·E[cell],
/// where r is the root log prior `[B·D,Z]`, f the tuples' event factors `[n,Z]`, P and E the
/// slot masses `[B·Q·Z]`; a non-finite input carries zero coefficient.
struct Surrogates {roots:Vec<i32>,root:Vec<f32>,factor:Vec<f32>,groups:Vec<i32>,cells:Vec<i32>,positive:Vec<f32>,empty:Vec<f32>,values:Vec<f32>}
impl Surrogates {
    fn new(tuples:usize,roots:usize)->Self {
        Self {roots:Vec::with_capacity(tuples),root:vec![0.0;tuples*roots],factor:vec![0.0;tuples*roots],groups:Vec::new(),cells:Vec::new(),
            positive:Vec::new(),empty:Vec::new(),values:Vec::with_capacity(tuples)}
    }
    fn nll(self,root:Tensor<3>,factors:Tensor<2>,positive:Tensor<3>,empty:Tensor<3>,device:&Device)->Tensor<1> {
        let n=self.values.len();let roots=factors.dims()[1];
        let index=|values:Vec<i32>|{let n=values.len();Tensor::<1,Int>::from_data(TensorData::new(values,[n]),device)};
        let weighted=|input:Tensor<2>,coefficients:Vec<f32>|{
            let dims=input.dims();let finite=input.clone().is_finite();
            input.mask_fill(finite.bool_not(),0.0)*Tensor::<2>::from_data(TensorData::new(coefficients,dims),device)
        };
        let [batch,documents,_]=root.dims();
        let mut surrogate=weighted(root.reshape([batch*documents,roots]).select(0,index(self.roots)),self.root).sum_dim(1).reshape([n])
            +weighted(factors,self.factor).sum_dim(1).reshape([n]);
        let cells=self.cells.len();
        if cells>0 {
            let (groups,cells_index)=(index(self.groups),index(self.cells));
            let slots=|masses:Tensor<3>,coefficients:Vec<f32>|{let [batch,queries,_]=masses.dims();
                weighted(masses.reshape([batch*queries*roots]).select(0,cells_index.clone()).reshape([cells,1]),coefficients).reshape([cells])};
            let terms=slots(positive,self.positive)+slots(empty,self.empty);
            surrogate=surrogate+Tensor::<1>::zeros([n],device).select_assign(0,groups,terms,burn::tensor::IndexingUpdateOp::Add);
        }
        surrogate.clone()-surrogate.detach()+Tensor::<1>::from_data(TensorData::new(self.values,[n]),device)
    }
}
impl TupleQuery<'_> {
    pub fn circuit_flows(&self,log_penalty:&Tensor<1>)->Result<LogCircuitFlows,String>{
        let step=self.scorer.step;let roots=step.prepared().root_states();let owners=self.scorer.locations.len();
        let weights=host(log_penalty.clone().inner()).into_iter().map(f64::from).collect::<Vec<_>>();
        let mut slots=std::array::from_fn::<_,4,_>(|_|[vec![f64::NEG_INFINITY;owners*roots],vec![f64::NEG_INFINITY;owners*roots]]);
        let mut events=[vec![f64::NEG_INFINITY;self.targets.len()*roots],vec![f64::NEG_INFINITY;self.targets.len()*roots]];
        for (group,(&(row,document,target),law)) in self.targets.iter().zip(&self.laws).enumerate(){
            let input=&self.scorer.inputs[row][document];let weight=weights[group];
            if weight==f64::NEG_INFINITY{continue;}
            // `log_responsibility` is a log tail mass from the count node's own log-sum-exp.
            let add=|cell:&mut f64,log_responsibility:f64|{*cell=log_add(*cell,weight+log_responsibility);};
            let all=input.posterior(&CountEvent::unconstrained(input.capacity()));let this=input.posterior(law);
            let materialised=input.materialised();
            let (at,ae)=(all.log_positive_roots(materialised),all.log_empty_roots(materialised));
            let (tr,tt,te)=(this.log_roots(),this.log_positive_roots(materialised),this.log_empty_roots(materialised));
            for i in 0..materialised{let owner=self.scorer.owners[row][document][i]*roots;
                for z in 0..roots{
                    // Complement penalty is -log P(tuple): numerator is channel 1,
                    // denominator channel 0; base masses have opposite channels.
                    add(&mut slots[0][0][owner+z],at[i][z]);add(&mut slots[1][0][owner+z],ae[i][z]);
                    add(&mut slots[2][1][owner+z],at[i][z]);add(&mut slots[3][1][owner+z],ae[i][z]);
                    if i!=target{
                        add(&mut slots[0][1][owner+z],tt[i][z]);add(&mut slots[2][0][owner+z],tt[i][z]);
                        add(&mut slots[1][1][owner+z],te[i][z]);add(&mut slots[3][0][owner+z],te[i][z]);
                    }
                }
            }
            let owner=self.scorer.owners[row][document][target]*roots;
            for z in 0..roots{add(&mut events[1][group*roots+z],tr[z]);add(&mut slots[2][0][owner+z],tr[z]);}
        }
        let device=step.hidden.clone().inner().device();let shape=[owners,roots,1];
        let seed=|values:&[f64],shape:[usize;3],device:&Device|values.iter().any(|value|value.is_finite())
            .then(||Tensor::from_data(TensorData::new(values.iter().map(|&value|value as f32).collect::<Vec<_>>(),shape),device));
        let pair=|values:&[Vec<f64>;2]|[seed(&values[0],shape,&device),seed(&values[1],shape,&device)];
        step.count_flows(&CountFlowSeeds{positive:pair(&slots[0]),empty:pair(&slots[1]),base_positive:pair(&slots[2]),base_empty:pair(&slots[3])},
            &[(&self.events,&self.bytes,[seed(&events[0],[self.targets.len(),roots,1],&device),seed(&events[1],[self.targets.len(),roots,1],&device)])])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One tuple of the fixture: document cell, materialised owners, surrogate coefficients, value.
    struct Tuple {cell:usize,owners:Vec<usize>,root:Vec<f32>,factor:Vec<f32>,positive:Vec<f32>,empty:Vec<f32>,value:f64}

    /// The per-tuple form the vectorised surrogates replace (one small graph per tuple).
    fn per_tuple(tuples:&[Tuple],root:Tensor<3>,factors:Tensor<2>,positive:Tensor<3>,empty:Tensor<3>,device:&Device)->Tensor<1> {
        let [batch,documents,roots]=root.dims();let [_,queries,_]=positive.dims();
        Tensor::cat(tuples.iter().enumerate().map(|(group,tuple)|{
            if tuple.value==f64::INFINITY {return Tensor::full([1],f32::INFINITY,device);}
            let (row,document)=(tuple.cell/documents,tuple.cell%documents);
            let mut surrogate=super::super::linear(root.clone().slice([row..row+1,document..document+1,0..roots]),tuple.root.clone(),device)
                +super::super::linear(factors.clone().slice([group..group+1,0..roots]),tuple.factor.clone(),device);
            if !tuple.owners.is_empty() {
                let indices=Tensor::<1,Int>::from_data(TensorData::new(tuple.owners.iter().map(|&owner|owner as i32).collect::<Vec<_>>(),
                    [tuple.owners.len()]),device);
                let select=|values:Tensor<3>|values.reshape([batch*queries,roots]).select(0,indices.clone());
                surrogate=surrogate+super::super::linear(select(positive.clone()),tuple.positive.clone(),device)
                    +super::super::linear(select(empty.clone()),tuple.empty.clone(),device);
            }
            surrogate.clone()-surrogate.detach()+Tensor::from_data(TensorData::new(vec![tuple.value as f32],[1]),device)
        }).collect(),0)
    }

    #[test]
    fn vectorised_tuple_surrogates_match_the_per_tuple_form_cube_cpu() {
        let device=Device::cpu().autodiff();
        let (batch,documents,queries,roots)=(2,2,3,3);
        let values=|count:usize,phase:f32|(0..count).map(|i|((i as f32+1.0)*phase).sin()-1.5).collect::<Vec<f32>>();
        let mut root=values(batch*documents*roots,0.37);root[4]=f32::NEG_INFINITY;
        let mut positive=values(batch*queries*roots,0.53);positive[7]=f32::NEG_INFINITY;
        let mut empty=values(batch*queries*roots,0.71);empty[2]=f32::NEG_INFINITY;
        let coefficients=|count:usize,phase:f32|(0..count).map(|i|((i as f32+2.0)*phase).cos()).collect::<Vec<f32>>();
        let tuples=vec![
            Tuple {cell:0,owners:vec![0,1],root:coefficients(roots,0.3),factor:coefficients(roots,0.4),positive:coefficients(2*roots,0.5),
                empty:coefficients(2*roots,0.6),value:2.25},
            Tuple {cell:1,owners:vec![2],root:coefficients(roots,0.7),factor:coefficients(roots,0.8),positive:coefficients(roots,0.9),
                empty:coefficients(roots,1.1),value:0.5},
            Tuple {cell:2,owners:vec![],root:coefficients(roots,1.3),factor:coefficients(roots,1.7),positive:vec![],empty:vec![],value:7.0},
            Tuple {cell:3,owners:vec![3,4,5],root:vec![0.0;roots],factor:vec![0.0;roots],positive:vec![0.0;3*roots],empty:vec![0.0;3*roots],
                value:f64::INFINITY},
            Tuple {cell:3,owners:vec![3,5,4],root:coefficients(roots,1.9),factor:coefficients(roots,2.3),positive:coefficients(3*roots,2.9),
                empty:coefficients(3*roots,3.1),value:1.0},
        ];
        let n=tuples.len();
        let mut factors=values(n*roots,0.91);factors[5]=f32::NEG_INFINITY;
        let leaf=|values:&[f32],shape:[usize;3]|Tensor::<3>::from_data(TensorData::new(values.to_vec(),shape),&device).require_grad();
        let run=|vectorised:bool|{
            let (root,positive,empty)=(leaf(&root,[batch,documents,roots]),leaf(&positive,[batch,queries,roots]),leaf(&empty,[batch,queries,roots]));
            let factors=Tensor::<2>::from_data(TensorData::new(factors.clone(),[n,roots]),&device).require_grad();
            let nll=if vectorised {
                let mut surrogates=Surrogates::new(n,roots);
                for (group,tuple) in tuples.iter().enumerate() {
                    surrogates.roots.push(tuple.cell as i32);surrogates.values.push(tuple.value as f32);
                    if tuple.value==f64::INFINITY {continue;}
                    surrogates.root[group*roots..(group+1)*roots].copy_from_slice(&tuple.root);
                    surrogates.factor[group*roots..(group+1)*roots].copy_from_slice(&tuple.factor);
                    for (i,&owner) in tuple.owners.iter().enumerate() {for z in 0..roots {
                        surrogates.groups.push(group as i32);surrogates.cells.push((owner*roots+z) as i32);
                        surrogates.positive.push(tuple.positive[i*roots+z]);surrogates.empty.push(tuple.empty[i*roots+z]);
                    }}
                }
                surrogates.nll(root.clone(),factors.clone(),positive.clone(),empty.clone(),&device)
            } else {per_tuple(&tuples,root.clone(),factors.clone(),positive.clone(),empty.clone(),&device)};
            let host=|value:Tensor<1>|value.inner().to_data().to_vec::<f32>().unwrap();
            let value=host(nll.clone());
            // A downstream weighting of the finite tuples, as the complement loss applies.
            let weights=Tensor::<1>::from_data(TensorData::new((0..n).map(|g|0.5+g as f32).collect::<Vec<_>>(),[n]),&device);
            let loss=(nll.clone().mask_fill(nll.is_finite().bool_not(),0.0)*weights).sum();
            let gradients=loss.backward();
            let three=|tensor:&Tensor<3>|tensor.grad(&gradients).unwrap().to_data().to_vec::<f32>().unwrap();
            (value,three(&root),factors.grad(&gradients).unwrap().to_data().to_vec::<f32>().unwrap(),three(&positive),three(&empty))
        };
        let (expected,actual)=(run(false),run(true));
        assert_eq!(expected.0.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),actual.0.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
            "values: {:?} vs {:?}",expected.0,actual.0);
        for (name,expected,actual) in [("root",&expected.1,&actual.1),("factors",&expected.2,&actual.2),
            ("positive",&expected.3,&actual.3),("empty",&expected.4,&actual.4)] {
            assert_eq!(expected.len(),actual.len());
            for (e,a) in expected.iter().zip(actual) {assert!((e-a).abs()<=1e-6*(1.0+e.abs()),"{name} gradient: {expected:?} vs {actual:?}");}
        }
        assert!(expected.3.iter().any(|&value|value!=0.0)&&expected.1.iter().any(|&value|value!=0.0));
    }
}
