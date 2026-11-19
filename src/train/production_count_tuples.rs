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
        let root=prepared.root_log_prior();
        let mut nlls=Vec::with_capacity(n);
        for (group,(&(row,document,slot),law)) in targets.iter().zip(&laws).enumerate(){
            let input=&self.inputs[row][document];let gradient=input.event_gradient(law);
            let materialised=input.materialised();
            let mut p=vec![0.0;materialised*roots];let mut e=p.clone();
            for i in 0..materialised{
                for z in 0..roots{p[i*roots+z]=gradient.positive[i][z] as f32;e[i*roots+z]=gradient.empty[i][z] as f32;}
            }
            for i in 0..slot.min(materialised){
                for z in 0..roots{p[i*roots+z]+=gradient.prefix[i][z] as f32;}
            }
            let coefficient=gradient.prefix[slot].iter().map(|&value|value as f32).collect();
            let mut surrogate=linear(root.clone().slice([row..row+1,document..document+1,0..roots]),
                gradient.root.iter().map(|&value|value as f32).collect(),&device)
                +linear(factors.clone().slice([group..group+1,0..roots]),coefficient,&device);
            if materialised>0{
                let indices=Tensor::<1,Int>::from_data(TensorData::new(self.owners[row][document][..materialised].iter()
                    .map(|&owner|owner as i32).collect::<Vec<_>>(),[materialised]),&device);
                let select=|values:Tensor<3>|{let [batch,queries,_]=values.dims();
                    values.reshape([batch*queries,roots]).select(0,indices.clone())};
                surrogate=surrogate+linear(select(positive.clone()),p,&device)+linear(select(empty.clone()),e,&device);
            }
            let value=-input.event_log_probability(law);
            if value==f64::INFINITY{
                nlls.push(Tensor::full([1],f32::INFINITY,&device));
            }else{
                if !value.is_finite(){return Err("retained count tuple has nonfinite probability".into());}
                nlls.push(surrogate.clone()-surrogate.detach()+Tensor::from_data(TensorData::new(vec![value as f32],[1]),&device));
            }
        }
        Ok(TupleQuery{scorer:self,nll:Tensor::cat(nlls,0),events,bytes:raw.bytes,targets,laws})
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
