//! Detached whole-document clean draws and canonical variational completions.
use super::*;
use crate::field_state::FieldAssignment;
use crate::gpu_sampling::GpuJointSample;
use burn::tensor::{IndexingUpdateOp,activation::log_softmax};
use std::collections::{BTreeMap,BTreeSet};


type EventRows=BTreeMap<(usize,usize,[i64;5]),BTreeSet<[usize;4]>>;

fn assemble_events(rows:EventRows,known:Vec<bool>,groups:usize,weights:Option<Tensor<1>>,device:&Device)
    ->Result<(JointGoldEvents,Vec<Vec<[usize;4]>>),String> {
    let mut query=Vec::with_capacity(rows.len());
    let mut values=Vec::with_capacity(rows.len()*5);
    let mut group=Vec::with_capacity(rows.len());
    let mut bytes=Vec::with_capacity(rows.len());
    let mut present=vec![false;groups];
    for ((id,owner,tuple),alternatives) in rows {
        present[id]=true;
        query.push(owner as i64);values.extend(tuple);group.push(id as i64);
        bytes.push(alternatives.into_iter().collect());
    }
    if present.iter().any(|&present|!present) {return Err("observed event has no supplied-inventory completion".into());}
    let mut events=JointGoldEvents::from_host(query,values,group,known,groups,device);
    if let Some(weights)=weights {events.group_weight=weights;}
    Ok((events,bytes))
}

pub(super) struct CleanUniforms {
    pub(super) slots:Tensor<3>,pub(super) bytes:Tensor<4>,pub(super) events:Tensor<1>,pub(super) byte_unions:Tensor<1>,
}

impl TripletStep {
    /// Keyed by (seed, document, purpose, logical slot): a caller that draws at several calls
    /// passes a purpose that differs per call.
    pub(super) fn clean_uniforms(&self,reference:&FieldReference,keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,purpose:usize)
        ->Result<CleanUniforms,String> {
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;let device=self.hidden.device();
        if keys.len()!=batch||logical_ids.len()!=owners {
            return Err("clean draw source/slot identity shape mismatch".into());
        }
        let mut slots=vec![0.0;owners*5];
        let mut bytes=vec![0.0;owners*4];let mut events=vec![0.0;owners];let mut byte_unions=events.clone();
        for row in 0..batch {
            if keys[row].len()!=self.context.document_ranges[row].len() {return Err("clean draw document keys differ from source".into());}
            for (document,&key) in keys[row].iter().enumerate() {
                for query in 0..queries {
                    let owner=row*queries+query;
                    if reference.owner_document(owner)!=self.context.slot_documents[row][query].map(|doc|(row,doc)) {
                        return Err("clean draw reference differs from source documents".into());
                    }
                    if self.context.slot_documents[row][query]!=Some(document) {continue;}
                    if reference.logical_slot(owner)!=Some(logical_ids[owner]) {return Err("clean draw logical slot differs from reference".into());}
                    for field in 0..5 {
                        slots[owner*5+field]=indexed_uniform(seed,key,purpose,logical_ids[owner],0,field+1);
                    }
                    for field in 0..4 {
                        bytes[owner*4+field]=indexed_uniform(seed,key,purpose,logical_ids[owner],0,field+8);
                    }
                    events[owner]=indexed_uniform(seed,key,purpose,logical_ids[owner],0,16);
                    byte_unions[owner]=indexed_uniform(seed,key,purpose,logical_ids[owner],0,17);
                }
            }
        }
        Ok(CleanUniforms {slots:float(slots,[batch,queries,5],&device),
            bytes:float(bytes,[batch,queries,1,4],&device),events:float(events,[owners],&device),byte_unions:float(byte_unions,[owners],&device)})
    }

    /// Close observed raw boundaries under every legal token/byte alias.
    /// Partial supplied-inventory events additionally enumerate inventory completions;
    /// other unknown endpoints stay integrated, and positive NONE stays distinct.
    pub(super) fn canonical_raw_events(&self,gold:&JointGoldEvents,bytes:&[Vec<[usize;4]>])
        ->Result<(JointGoldEvents,Vec<Vec<[usize;4]>>),String> {
        if bytes.len()!=gold.queries().len() {return Err("byte alternatives differ from token events".into());}
        if !(0..gold.groups).any(|group|gold.known_fields()[group*5+1..group*5+5].iter().any(|&known|known)) {
            return Ok((gold.clone(),bytes.to_vec()));
        }
        let [batch,queries,_]=self.hidden.dims();let mut known=gold.known_fields().to_vec();let mut rows=EventRows::new();
        let mut observed=BTreeSet::new();
        // Every legal alias of one raw offset; the lookup scans the row's tokens, and an event set
        // repeats few raw offsets over many owners and alternatives.
        let mut aliases_at=BTreeMap::<(usize,usize,usize),Vec<PointerEndpoint>>::new();
        for (event,alternatives) in bytes.iter().enumerate() {
            let group=gold.alternative_groups()[event] as usize;let owner=gold.queries()[event] as usize;
            if owner>=batch*queries {return Err("observed event owner is outside source slots".into());}
            let row=owner/queries;let query=owner%queries;
            let document=self.context.slot_documents[row][query].ok_or("observed event addresses padding")?;
            let mask=&gold.known_fields()[group*5..group*5+5];
            let tuple:[i64;5]=gold.coordinates()[event*5..event*5+5].try_into().unwrap();
            let endpoint_known=mask[1..].iter().any(|&known|known);
            if !endpoint_known {
                rows.entry((group,owner,tuple)).or_default().extend(alternatives.iter().copied());continue;
            }
            if let Some(supplied)=self.supplied_spans.as_ref().filter(|_|!mask[1..].iter().all(|&known|known)) {
                if mask[0]&&tuple[0] as usize==self.no_relation {continue;}
                known[group*5+1..group*5+5].fill(true);
                let inventory=&supplied.spans[row][document];
                for &subject in inventory {for &object in inventory {
                    let tokens=[subject[0],subject[1],object[0],object[1]];
                    let selected=[subject[2],subject[3],object[2],object[3]];
                    let matches=alternatives.iter().any(|bytes|(0..4).all(|field| {
                        if !mask[field+1] {return true;}
                        let target=PointerEndpoint {token:tuple[field+1] as usize,byte_offset:bytes[field]};
                        let actual=PointerEndpoint {token:tokens[field],byte_offset:selected[field]};
                        self.context.legal(row,query,target)&&self.context.raw_offset(row,target)==self.context.raw_offset(row,actual)
                            &&target.token!=self.context.none
                    }));
                    if matches {
                        let tuple=[tuple[0],tokens[0] as i64,tokens[1] as i64,tokens[2] as i64,tokens[3] as i64];
                        rows.entry((group,owner,tuple)).or_default().insert(selected);
                    }
                }}
                continue;
            }
            for bytes in alternatives {
                let aliases:[Vec<PointerEndpoint>;4]=std::array::from_fn(|field| {
                    let endpoint=PointerEndpoint {token:tuple[field+1] as usize,byte_offset:if mask[field+1]{bytes[field]}else{0}};
                    if mask[field+1]&&self.context.legal(row,query,endpoint) {
                        if let Some(raw)=self.context.raw_offset(row,endpoint) {
                            return aliases_at.entry((row,document,raw)).or_insert_with(||self.context.endpoints(row,document,raw)).clone();
                        }
                    }
                    vec![endpoint]
                });
                // Already-closed events and overlapping byte unions must not
                // expand (or count) one canonical assignment more than once.
                let identity:[PointerEndpoint;4]=std::array::from_fn(|field|aliases[field][0]);
                if !observed.insert((group,owner,tuple[0],identity)) {continue;}
                // Endpoints are annotation fields, not an emitted-span proposal:
                // retain reversed/incoherent pairs and the separate NONE class.
                for &ss in &aliases[0] {for &se in &aliases[1] {for &os in &aliases[2] {for &oe in &aliases[3] {
                    let endpoints=[ss,se,os,oe];
                    let tuple=[tuple[0],ss.token as i64,se.token as i64,os.token as i64,oe.token as i64];
                    rows.entry((group,owner,tuple)).or_default().insert(endpoints.map(|endpoint|endpoint.byte_offset));
                }}}}
            }
        }
        let mut present=vec![false;gold.groups];
        for &(group,_,_) in rows.keys(){present[group]=true;}
        for (group,&present) in present.iter().enumerate() {if !present {
            let event=gold.alternative_groups().iter().position(|&id|id as usize==group).unwrap();
            let owner=gold.queries()[event] as usize;
            known[group*5..group*5+5].fill(true);
            // Preserve a genuine zero-mass event, not an invented completion.
            // Canonical EMPTY cannot have these active NONE endpoints.
            rows.entry((group,owner,[self.no_relation as i64,self.context.none as i64,self.context.none as i64,
                self.context.none as i64,self.context.none as i64])).or_default().insert([0;4]);
        }}
        assemble_events(rows,known,gold.groups,Some(gold.group_weight.clone()),&self.hidden.device())
    }

    pub(super) fn conditional_byte_union(&self,gold:&JointGoldEvents,alternatives:&[Vec<[usize;4]>],selected:Tensor<1,Int>,
        bytes:Tensor<3,Int>,uniforms:Tensor<1>)->Result<(Tensor<3,Int>,Tensor<1,Bool>),String> {
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;let device=self.hidden.device();
        let count=gold.queries().len();
        if count==0 {return Ok((bytes,boolean(vec![true;owners],[owners],&device)));}
        let mut points=Vec::<[usize;4]>::new();let mut point_map=BTreeMap::new();
        let mut point_indices=Vec::new();let mut point_groups=Vec::new();
        let mut tuple_bytes=Vec::new();let mut event_tuples=vec![Vec::new();count];let mut masks=Vec::with_capacity((count+1)*4);
        for (event,alternatives) in alternatives.iter().enumerate() {
            let group=gold.alternative_groups()[event] as usize;let owner=gold.queries()[event] as usize;
            let mask=&gold.known_fields()[group*5+1..group*5+5];masks.extend_from_slice(mask);
            let tokens:[usize;4]=std::array::from_fn(|field|gold.coordinates()[event*5+field+1] as usize);
            let inventory=self.supplied_spans.as_ref().map(|supplied| {
                let document=self.context.slot_documents[owner/queries][owner%queries].unwrap();
                &supplied.spans[owner/queries][document]
            });
            let candidates: BTreeSet<[usize;4]>=if !mask.iter().any(|&known|known) {
                [[0;4]].into_iter().collect()
            }else{
                alternatives.iter().copied().filter(|bytes| {
                    (0..4).all(|field|!mask[field]||self.context.legal(owner/queries,owner%queries,
                        PointerEndpoint {token:tokens[field],byte_offset:bytes[field]}))
                        &&inventory.is_none_or(|inventory|(0..2).all(|role|inventory.contains(
                            &[tokens[role*2],tokens[role*2+1],bytes[role*2],bytes[role*2+1]])))
                }).map(|bytes|std::array::from_fn(|field|if mask[field]{bytes[field]}else{0})).collect()
            };
            for bytes in candidates {
                let tuple=tuple_bytes.len();tuple_bytes.push(bytes);event_tuples[event].push(tuple);
                for field in 0..4 {if mask[field] {
                    let point=[field,owner,tokens[field],bytes[field]];
                    let index=*point_map.entry(point).or_insert_with(||{let index=points.len();points.push(point);index});
                    point_indices.push(index as i32);point_groups.push(tuple as i32);
                }}
            }
        }
        let tuples=tuple_bytes.len();let refs=point_indices.len();
        let scores=if refs==0 {Tensor::zeros([tuples],&device)}else {
            let probabilities=self.raw_byte_point_log_probs(&points).select(0,int(point_indices,[refs],&device));
            Tensor::zeros([tuples],&device).select_assign(0,int(point_groups,[refs],&device),probabilities,IndexingUpdateOp::Add)
        };
        let width=event_tuples.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let mut table=vec![-1i32;(count+1)*width];
        for (event,tuples) in event_tuples.iter().enumerate() {for (rank,&tuple) in tuples.iter().enumerate(){table[event*width+rank]=tuple as i32;}}
        table[count*width]=tuples as i32;
        let table=int(table,[count+1,width],&device);let absent=table.clone().lower_elem(0);
        let scores=Tensor::cat(vec![scores,Tensor::zeros([1],&device)],0)
            .select(0,table.clone().mask_fill(absent.clone(),0).reshape([(count+1)*width])).reshape([count+1,width])
            .mask_fill(absent,f32::NEG_INFINITY);
        let unknown=selected.clone().lower_elem(0);
        let selected=selected.mask_fill(unknown,count as i64);
        let scores=scores.select(0,selected.clone());let no_mass=scores.clone().equal_elem(f32::NEG_INFINITY).all_dim(1);
        let probability=log_softmax(scores.mask_fill(no_mass.clone().expand([owners,width]),0.0),1)
            .mask_fill(no_mass.expand([owners,width]),f32::NEG_INFINITY).exp();
        let choices=crate::byte_contraction::selected_byte_choices(probability,uniforms,
            Tensor::<1,Int>::arange(0..owners as i64,&device));
        let unsupported=choices.clone().lower_elem(0);
        let indices=table.select(0,selected.clone()).gather(1,choices.mask_fill(unsupported.clone(),0).reshape([owners,1])).reshape([owners]);
        let unsupported=unsupported.bool_or(indices.clone().lower_elem(0));
        tuple_bytes.push([0;4]);masks.extend([false;4]);
        let values=int(tuple_bytes.into_iter().flat_map(|bytes|bytes.map(|byte|byte as i32)).collect(),[tuples+1,4],&device)
            .select(0,indices.mask_fill(unsupported.clone(),0));
        let mask=boolean(masks,[count+1,4],&device).select(0,selected);
        Ok((bytes.reshape([owners,4]).mask_where(mask,values).reshape([owners,1,4]),unsupported.bool_not()))
    }

    pub(super) fn clean_assignments(&self,sample:GpuJointSample,reference:&FieldReference)->Result<Vec<Option<FieldAssignment>>,String> {
        let [batch,queries,_,_]=sample.tokens.dims();let owners=batch*queries;
        let valid=dre_core::profile::host_readback("clean_assignment_valid",||sample.valid.to_data().try_to_vec_as::<bool>()).map_err(|error|format!("clean draw validity: {error:?}"))?;
        let tokens=dre_core::profile::host_readback("clean_assignment_tokens",||sample.tokens.to_data().try_to_vec_as::<i64>()).map_err(|error|format!("clean draw tokens: {error:?}"))?;
        let bytes=dre_core::profile::host_readback("clean_assignment_bytes",||sample.bytes.to_data().try_to_vec_as::<i64>()).map_err(|error|format!("clean draw bytes: {error:?}"))?;
        let mut assignments=Vec::with_capacity(owners);
        for owner in 0..owners {
            if reference.owner_document(owner).is_none() {assignments.push(None);continue;}
            if !valid[owner] {return Err(format!("undefined clean document conditional at slot {owner}"));}
            let relation=usize::try_from(tokens[owner*5]).map_err(|_|"negative clean relation")?;
            if relation>=self.relations.dims()[0] {return Err("clean relation outside current inventory".into());}
            let mut endpoints=[PointerEndpoint {token:self.context.none,byte_offset:0};4];
            if relation!=self.no_relation {for field in 0..4 {
                let token=usize::try_from(tokens[owner*5+field+1]).map_err(|_|"negative clean endpoint token")?;
                let byte_offset=usize::try_from(bytes[owner*4+field]).map_err(|_|"negative clean endpoint byte")?;
                let endpoint=PointerEndpoint {token,byte_offset};
                if reference.canonical_index(owner,endpoint).is_none() {return Err("clean endpoint outside canonical source support".into());}
                endpoints[field]=endpoint;
            }}
            assignments.push(Some(FieldAssignment {relation,endpoints}));
        }
        Ok(assignments)
    }

    pub(super) fn complete_raw_events(&self,assignments:&[Option<FieldAssignment>],reference:&FieldReference)
        ->Result<(JointGoldEvents,Vec<Vec<[usize;4]>>),String> {
        let fields=assignments.iter().enumerate().filter_map(|(owner,assignment)|assignment.as_ref().map(|assignment|{
            let mut values=[Some(assignment.relation),None,None,None,None];
            if assignment.relation!=self.no_relation {
                for field in 0..4 {
                    values[field+1]=Some(reference.canonical_index(owner,assignment.endpoints[field]).ok_or("completion endpoint outside canonical support")?);
                }
            }
            Ok((owner,values))
        })).collect::<Result<Vec<_>,String>>()?;
        self.canonical_events(&fields,reference)
    }

    /// One event group per `(owner, canonical values)` entry in order: the known fields at their
    /// canonical values, every legal token/byte alias of each known boundary listed, so the alias
    /// closure is the identity on them. Unknown fields are integrated; ⊥ is not a known value.
    pub(super) fn canonical_events(&self,fields:&[(usize,[Option<usize>;5])],reference:&FieldReference)
        ->Result<(JointGoldEvents,Vec<Vec<[usize;4]>>),String> {
        let mut rows=EventRows::new();let mut known=Vec::with_capacity(fields.len()*5);
        let unknown=[PointerEndpoint {token:0,byte_offset:0}];
        for (group,&(owner,values)) in fields.iter().enumerate() {
            known.extend(values.map(|value|value.is_some()));
            let aliases:[&[PointerEndpoint];4]=std::array::from_fn(|field|values[field+1].map_or(&unknown[..],|index|reference.aliases(owner,index)));
            if aliases.iter().any(|aliases|aliases.is_empty()) {return Err("known endpoint has no source alias".into());}
            for &ss in aliases[0] {for &se in aliases[1] {for &os in aliases[2] {for &oe in aliases[3] {
                let endpoints=[ss,se,os,oe];
                let tuple=[values[0].unwrap_or(0) as i64,ss.token as i64,se.token as i64,os.token as i64,oe.token as i64];
                rows.entry((group,owner,tuple)).or_default().insert(endpoints.map(|endpoint|endpoint.byte_offset));
            }}}}
        }
        assemble_events(rows,known,fields.len(),None,&self.hidden.device())
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use dre_core::DocumentLayout;
    use crate::count_node::{CountEvent,CountInputs};

    struct TestCompletion{assignments:Vec<Option<FieldAssignment>>,log_probability:Tensor<2>}
    fn count_inputs(step:&TripletStep,reference:&FieldReference,ids:&[usize])->Vec<CountInputs>{
        step.count_slots(reference,ids).unwrap().into_iter().map(|mut row|{
            let slots=row.remove(0);
            slots.inputs(vec![vec![0.2f64.ln(),0.5f64.ln(),0.3f64.ln()],
                vec![0.4f64.ln(),0.15f64.ln(),0.45f64.ln()]],vec![0.0;3]).unwrap()
        }).collect()
    }
    fn event_laws(step:&TripletStep,inputs:&[CountInputs],gold:&JointGoldEvents,bytes:&[Vec<[usize;4]>],
        exact:Option<&[usize]>)->Vec<CountEvent>{
        let roots=inputs[0].roots();let queries=step.hidden.dims()[1];
        let factors=step.count_raw_event_factors(gold,bytes).inner().to_data().try_to_vec_as::<f32>().unwrap();
        let mut prefix=vec![Vec::new();inputs.len()];
        for (group,&owner) in gold.group_owners().iter().enumerate(){
            let row=owner as usize/queries;assert_eq!(prefix[row].len(),owner as usize%queries);
            prefix[row].push(factors[group*roots..(group+1)*roots].iter().map(|&value|f64::from(value)).collect());
        }
        prefix.into_iter().enumerate().map(|(row,prefix)|CountEvent{
            min:exact.map_or(prefix.len(),|counts|counts[row]),max:exact.map_or(2,|counts|counts[row]),prefix}).collect()
    }
    fn counted_completion(step:&TripletStep,gold:&JointGoldEvents,bytes:&[Vec<[usize;4]>],reference:&FieldReference,
        keys:&[Vec<u64>],ids:&[usize],seed:u64,purpose:usize)->Result<TestCompletion,String>{
        let inputs=count_inputs(step,reference,ids);let laws=event_laws(step,&inputs,gold,bytes,None);
        let choices=inputs.iter().zip(&laws).enumerate().map(|(row,(input,event))|{
            use crate::count_field::CountRandom;
            input.posterior(event).draw(CountRandom::new(keys[row][0],seed,purpose,TRIPLET_STEPS).uniform())
                .map(|choice|vec![choice]).ok_or_else(||"observed count event has zero mass".to_string())
        }).collect::<Result<Vec<_>,_>>()?;
        let assignments=step.complete_counted(gold,bytes,reference,&choices,keys,ids,seed,purpose)?;
        let (full,full_bytes)=step.positive_raw_events(&assignments,reference)?;
        let counts=choices.iter().map(|row|row[0].1).collect::<Vec<_>>();
        let complete=event_laws(step,&inputs,&full,&full_bytes,Some(&counts));
        let logs=inputs.iter().zip(complete).zip(laws).map(|((input,full),observed)|
            (input.event_log_probability(&full)-input.event_log_probability(&observed)) as f32).collect::<Vec<_>>();
        Ok(TestCompletion{assignments,log_probability:float(logs,[inputs.len(),1],&step.hidden.device())})
    }

    fn fixture(supplied:bool)->(TripletStep,FieldReference,Vec<Vec<u64>>,Vec<usize>) {
        let device=Device::cpu();
        let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![2]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
            &[crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(0,2)]}],
            Tensor::zeros([2],&device)).unwrap();
        let model=JointCircuitConfig::new(2).with_states(2).init(&device);
        let hidden=Tensor::zeros([1,2,2],&device);let relation_logits=Tensor::zeros([1,2,3],&device);
        let token_logits=std::array::from_fn(|_|Tensor::zeros([1,2,3],&device));
        let byte_queries=std::array::from_fn(|_|Tensor::zeros([1,2,2],&device));
        let relations=Tensor::zeros([3,2],&device);let supplied_evidence=CircuitEvidence::empty(1,2,&device);
        let call=model.call(hidden.clone(),relation_logits.clone(),&token_logits,&model.endpoint_tables(&context),&relations,
            &RelationDomains::all_source(&context,3,0),&Tensor::ones([1,2],&device),&supplied_evidence);
        let circuit=call.with_document_root(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,2,2,2],&device))
            .weighted(&[None,None,None,None,None],0);
        let spans=vec![vec![vec![[0,0,0,1],[1,1,1,2]]]];
        let projection=GpuByteProjection::new(&byte_queries,&context);
        let sampling_source=Arc::new(GpuSamplingSource::new(&context,supplied.then_some(spans.as_slice())).unwrap());
        let mut step=TripletStep {circuit,supplied:supplied_evidence,relations,hidden,relation_logits,token_logits,byte_queries,
            revealed:Tensor::zeros([1,2,5],&device),soft_mask_strength:None,
            context:context.clone(),byte_log_evidence:None,sampling_source,
            conditioning:None,unweighted:None,unary:None,flow_reference:None,flow_relation_supports:None,
            byte_source:projection.source.clone(),byte_projection:OnceLock::from(Arc::new(projection)),supplied_spans:None,
            no_relation:0,prepared:OnceLock::new(),decisions:OnceLock::new(),read_only:OnceLock::new()};
        if supplied {
            let inventory=step.prepare_supplied_spans(&spans,0).unwrap();
            step.circuit=step.circuit.with_supplied_spans(Some(inventory.clone()));step.supplied_spans=Some(inventory);
        }
        let reference=FieldReference::new(&plan,&context).unwrap();
        let logical_ids=(0..2).map(|owner|reference.logical_slot(owner).unwrap()).collect();
        (step,reference,vec![vec![12345]],logical_ids)
    }

    #[test]
    fn canonical_completion_point_mass_has_zero_alias_entropy_cube_cpu() {
        let (step,reference,keys,logical_ids)=fixture(false);
        // Metadata-only coverage reuses this case's existing circuit fixture;
        // it adds no head, circuit preparation, sampler, or required test case.
        let device=step.hidden.device();let mut metadata=step.clone();
        let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![2]]).unwrap();
        metadata.context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
            &[crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]}],
            Tensor::zeros([2],&device)).unwrap();
        metadata.no_relation=2;
        let observed=JointGoldEvents::from_host(vec![0],vec![0,0,0,1,1],vec![0],vec![true;5],1,&device);
        let (closed,closed_bytes)=metadata.canonical_raw_events(&observed,&[vec![[0,3,0,1]]]).unwrap();
        let actual: BTreeMap<Vec<i64>,Vec<[usize;4]>>=closed.coordinates().chunks_exact(5).map(|tuple|tuple.to_vec())
            .zip(closed_bytes.iter().cloned()).collect();
        let expected: BTreeMap<Vec<i64>,Vec<[usize;4]>>=[
            (vec![0,0,0,0,1],vec![[0,3,3,1]]),(vec![0,0,0,1,1],vec![[0,3,0,1]]),
            (vec![0,0,1,0,1],vec![[0,0,3,1]]),(vec![0,0,1,1,1],vec![[0,0,0,1]]),
        ].into_iter().collect();
        assert_eq!(closed.queries(),&[0;4]);assert_eq!(actual,expected,"both raw3 fields keep every independent alias");
        let (again,again_bytes)=metadata.canonical_raw_events(&closed,&closed_bytes).unwrap();
        assert_eq!(again.coordinates(),closed.coordinates());assert_eq!(again.alternative_groups(),closed.alternative_groups());
        assert_eq!(again.known_fields(),closed.known_fields());assert_eq!(again_bytes,closed_bytes);
        let duplicate=JointGoldEvents::from_host(vec![0,0],vec![0,0,0,1,1,0,0,1,0,1],vec![0,0],vec![true;5],1,&device);
        let (again,again_bytes)=metadata.canonical_raw_events(&duplicate,
            &[vec![[0,3,0,1],[0,3,0,1]],vec![[0,0,3,1]]]).unwrap();
        assert_eq!(again.coordinates(),closed.coordinates());assert_eq!(again_bytes,closed_bytes,
            "overlapping and repeated encoding alternatives do not duplicate canonical mass");
        let partial=JointGoldEvents::from_host(vec![0,0],vec![0,0,0,1,1,1,1,1,0,0],vec![0,0],
            vec![false,false,true,false,false],1,&device);
        let (partial,partial_bytes)=metadata.canonical_raw_events(&partial,
            &[vec![[0,3,0,1],[3,3,1,0]],vec![[3,0,3,1]]]).unwrap();
        assert_eq!(partial.coordinates(),&[0,0,0,0,0,0,0,1,0,0]);
        assert_eq!(partial.known_fields(),&[false,false,true,false,false]);
        assert_eq!(partial_bytes,vec![vec![[0,3,0,0]],vec![[0;4]]],
            "unknown relation, tokens, and bytes stay unconditioned before union deduplication");
        let none=metadata.context.none as i64;
        let incoherent=JointGoldEvents::from_host(vec![0],vec![0,1,0,none,none],vec![0],vec![true;5],1,&device);
        let (incoherent_closed,incoherent_bytes)=metadata.canonical_raw_events(&incoherent,&[vec![[1,0,0,0]]]).unwrap();
        assert_eq!(incoherent_closed.coordinates(),incoherent.coordinates(),"reversed positive fields are not output proposals");
        assert_eq!(incoherent_bytes,vec![vec![[1,0,0,0]]],"positive NONE remains a singleton byte-zero class");
        let empty=JointGoldEvents::from_host(vec![0],vec![2,0,0,0,0],vec![0],vec![true,false,false,false,false],1,&device);
        let (empty_closed,empty_bytes)=metadata.canonical_raw_events(&empty,&[vec![]]).unwrap();
        assert_eq!(empty_closed.coordinates(),empty.coordinates());assert_eq!(empty_closed.known_fields(),empty.known_fields());
        assert_eq!(empty_bytes,vec![Vec::<[usize;4]>::new()],"EMPTY integrates its endpoints");
        let target=Some(FieldAssignment {relation:1,endpoints:[PointerEndpoint {token:0,byte_offset:0};4]});
        let (gold,bytes)=step.complete_raw_events(&[target.clone(),target],&reference).unwrap();
        assert_eq!(gold.queries().len(),32,"all sixteen endpoint encodings per slot remain in the event");
        let completion=counted_completion(&step,&gold,&bytes,&reference,&keys,&logical_ids,7,43).unwrap();
        let log=completion.log_probability.to_data().try_to_vec_as::<f32>().unwrap();
        assert!(log.iter().all(|value|value.abs()<1e-5),"canonical completion entropy is zero, not encoding entropy: {log:?}");
        for (owner,assignment) in completion.assignments.iter().enumerate() {
            let assignment=assignment.as_ref().unwrap();assert_eq!(assignment.relation,1);
            assert!(assignment.endpoints.iter().all(|&endpoint|reference.canonical_index(owner,endpoint)==Some(0)));
        }
    }

    #[test]
    fn completion_preserves_correlated_byte_union_and_unknown_slot_cube_cpu() {
        let (step,reference,keys,logical_ids)=fixture(false);
        let device=step.hidden.device();let mut rows=EventRows::new();
        for code in 0..16 {
            let tuple=[1,code&1,(code>>1)&1,(code>>2)&1,(code>>3)&1];
            rows.entry((0,0,tuple)).or_default().extend([[0,1,0,1],[1,2,1,2]]);
        }
        let (gold,bytes)=assemble_events(rows,vec![true;5],1,None,&device).unwrap();
        let completion=counted_completion(&step,&gold,&bytes,&reference,&keys,&logical_ids,17,43).unwrap();
        let first=completion.assignments[0].as_ref().unwrap();
        let raw=first.endpoints.map(|endpoint|step.context.raw_offset(0,endpoint).unwrap());
        assert!([[0,1,0,1],[1,2,1,2]].contains(&raw),"correlated byte alternatives must not factorize: {raw:?}");
        let unknown=completion.assignments[1].as_ref().unwrap();
        let mut expected=-2.0f64.ln();
        // Given the symmetric root-marginal count law, C=1 has mass .325/.7.
        expected+=if unknown.relation==0 {(0.325f64/0.7).ln()}else{(0.375f64/0.7).ln()};
        if unknown.relation!=0 {expected-=2.0f64.ln();for &endpoint in &unknown.endpoints {
            expected+=if endpoint.token==step.context.none {(1.0f64/3.0).ln()}else{(2.0f64/9.0).ln()};
        }}
        let actual=completion.log_probability.to_data().try_to_vec_as::<f32>().unwrap()[0] as f64;
        assert!((actual-expected).abs()<2e-5,"canonical unknown-slot integration: {actual} != {expected}");
    }

    #[test]
    fn supplied_partial_completion_matches_raw_alias_and_excludes_empty_cube_cpu() {
        let (step,reference,keys,logical_ids)=fixture(true);let device=step.hidden.device();
        // The observed address is an alias of the inventory's token-zero start.
        let gold=JointGoldEvents::from_host(vec![0],vec![0,1,0,0,0],vec![0],
            vec![false,true,false,false,false],1,&device);
        let completion=counted_completion(&step,&gold,&[vec![[0;4]]],&reference,&keys,&logical_ids,31,43).unwrap();
        let assignment=completion.assignments[0].as_ref().unwrap();
        assert_ne!(assignment.relation,0,"an observed active endpoint excludes canonical EMPTY");
        assert_eq!(step.context.raw_offset(0,assignment.endpoints[0]),Some(0));
        assert_eq!(step.context.raw_offset(0,assignment.endpoints[1]),Some(1));
        let (expanded,_)=step.canonical_raw_events(&gold,&[vec![[0;4]]]).unwrap();
        assert!(expanded.known_fields()[1..5].iter().all(|&known|known));
    }
    #[test]
    fn clean_draw_keeps_positive_none_and_integrates_empty_endpoints_cube_cpu() {
        let (mut step,reference,keys,logical_ids)=fixture(false);
        let device=step.hidden.device();let targets=[2usize,0,1,0];
        let weights=std::array::from_fn(|field|Some(if field==0 {
            float(vec![f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,f32::NEG_INFINITY],[1,2,3],&device)
        }else{
            let mut values=vec![f32::NEG_INFINITY;6];values[targets[field-1]]=0.0;
            float(values,[1,2,3],&device)
        }));
        step.circuit=step.circuit.weighted(&weights,0);
        let assignments=step.sample_clean_counted(&reference,&[vec![(0,1)]],&keys,&logical_ids,57,45).unwrap();
        let positive=assignments[0].as_ref().unwrap();assert_eq!(positive.relation,1);
        assert_eq!(positive.endpoints.map(|endpoint|endpoint.token),targets);
        assert_eq!(positive.endpoints[0].byte_offset,0);
        let empty=assignments[1].as_ref().unwrap();assert_eq!(empty.relation,0);
        assert!(empty.endpoints.iter().all(|endpoint|endpoint.token==step.context.none&&endpoint.byte_offset==0));
    }

    #[test]
    fn impossible_partial_inventory_event_retains_zero_mass_cube_cpu() {
        let (step,reference,keys,logical_ids)=fixture(true);let device=step.hidden.device();
        let gold=JointGoldEvents::from_host(vec![0],vec![0,2,0,0,0],vec![0],
            vec![false,true,false,false,false],1,&device);
        let (expanded,bytes)=step.canonical_raw_events(&gold,&[vec![[0;4]]]).unwrap();
        let nll=step.prepared().joint_event_nll_with_log_factors(&expanded,&step.raw_log_factors(&expanded,&bytes));
        assert_eq!(nll.to_data().try_to_vec_as::<f32>().unwrap(),vec![f32::INFINITY]);
        assert!(counted_completion(&step,&gold,&[vec![[0;4]]],&reference,&keys,&logical_ids,61,43).is_err());
    }

    fn oracle_fixture(rows:usize,device:&Device)->(TripletStep,FieldReference,Vec<Vec<u64>>,Vec<usize>,Vec<f64>) {
        let (circuit,context,plan,oracle)=crate::joint_circuit::canonical_completion_fixture(rows,device);
        let byte_queries=std::array::from_fn(|_|Tensor::zeros([rows,2,2],device));
        let projection=GpuByteProjection::new(&byte_queries,&context);
        let step=TripletStep {
            circuit,supplied:CircuitEvidence::empty(rows,2,device),relations:Tensor::zeros([2,2],device),
            hidden:Tensor::zeros([rows,2,2],device),relation_logits:Tensor::zeros([rows,2,2],device),
            token_logits:std::array::from_fn(|_|Tensor::zeros([rows,2,3],device)),byte_queries,
            revealed:Tensor::zeros([rows,2,5],device),soft_mask_strength:None,
            context:context.clone(),byte_log_evidence:None,
            sampling_source:Arc::new(GpuSamplingSource::new(&context,None).unwrap()),
            conditioning:None,unweighted:None,unary:None,flow_reference:None,flow_relation_supports:None,
            byte_source:projection.source.clone(),byte_projection:OnceLock::from(Arc::new(projection)),supplied_spans:None,
            no_relation:0,prepared:OnceLock::new(),decisions:OnceLock::new(),read_only:OnceLock::new(),
        };
        let reference=FieldReference::new(&plan,&context).unwrap();
        let logical_ids=(0..rows*2).map(|owner|reference.logical_slot(owner).unwrap()).collect();
        (step,reference,(0..rows).map(|row|vec![100_000+row as u64]).collect(),logical_ids,oracle)
    }

    fn binary_assignment(code:usize)->Option<FieldAssignment> {
        Some(FieldAssignment {relation:usize::from(code!=0),endpoints:std::array::from_fn(|field|PointerEndpoint {
            token:if code==0||((code-1)>>field)&1!=0 {2}else{0},byte_offset:0,
        })})
    }

    fn binary_code(assignment:&FieldAssignment)->usize {
        if assignment.relation==0 {0}else {
            assert_eq!(assignment.relation,1);
            1+assignment.endpoints.iter().enumerate().map(|(field,endpoint)|usize::from(endpoint.token==2)<<field).sum::<usize>()
        }
    }

    fn observed_boundary_event(rows:usize,device:&Device)->(JointGoldEvents,Vec<Vec<[usize;4]>>) {
        let gold=JointGoldEvents::from_host((0..rows).flat_map(|row|[row as i64*2;2]).collect(),
            (0..rows).flat_map(|_|[0,0,0,0,0,0,1,0,0,0]).collect(),
            (0..rows).flat_map(|row|[row as i64;2]).collect(),
            [false,true,false,false,false].repeat(rows),rows,device);
        (gold,vec![vec![[0;4]];rows*2])
    }

    #[test]
    fn canonical_completion_full_conditional_law_and_entropy_cube_cpu() {
        let observed=|left:usize|left>0&&(left-1)&1==0;
        let device=Device::cpu();
        let (step,reference,_,ids,oracle)=oracle_fixture(1,&device);
        assert!((oracle.iter().sum::<f64>()-1.0).abs()<1e-12);
        let observed_mass: f64=oracle.iter().enumerate().filter(|(index,_)|observed(index/17)).map(|(_,p)|p).sum();
        let expected:Vec<_>=oracle.iter().enumerate().map(|(index,&p)|if observed(index/17){p/observed_mass}else{0.0}).collect();
        let (gold,bytes)=observed_boundary_event(1,&device);
        let inputs=count_inputs(&step,&reference,&ids);let input=&inputs[0];
        let observed_laws=event_laws(&step,&inputs,&gold,&bytes,None);
        // Query each distinct positive slot value once on one identical document,
        // rather than constructing 136 duplicate circuit rows. All 136 joint
        // outcomes, entropy and normalisation assertions below are unchanged.
        let mut owners=Vec::new();let mut values=Vec::new();
        for owner in 0..2{for code in 1..17{
            let assignment=binary_assignment(code).unwrap();owners.push(owner as i64);
            values.extend([1,assignment.endpoints[0].token as i64,assignment.endpoints[1].token as i64,
                assignment.endpoints[2].token as i64,assignment.endpoints[3].token as i64]);
        }}
        let full=JointGoldEvents::from_host(owners,values,(0..32).collect(),vec![true;32*5],32,&device);
        let factors=step.count_raw_event_factors(&full,&vec![vec![[0;4]];32]).inner().to_data().try_to_vec_as::<f32>().unwrap();
        let roots=input.roots();
        let factor=|slot:usize,code:usize|factors[(slot*16+code-1)*roots..(slot*16+code)*roots]
            .iter().map(|&value|f64::from(value)).collect::<Vec<_>>();
        let mut actual_total=0.0;let mut actual_log_mean=0.0;let mut expected_log_mean=0.0;
        let mut checked=0;
        for left in 0..17 {if observed(left) {for right in 0..17 {
            let probability=expected[left*17+right];assert!(probability>0.0);
            let count=if right==0{1}else{2};let mut prefix=vec![factor(0,left)];
            if right>0{prefix.push(factor(1,right));}
            let log=input.event_log_probability(&CountEvent{min:count,max:count,prefix})
                -input.event_log_probability(&observed_laws[0]);
            assert!((log-probability.ln()).abs()<8e-5*(1.0+probability.ln().abs()),
                "canonical conditional ({left},{right}): {log} != {}",probability.ln());
            checked+=1;
            if left==1&&right==0 {println!("CANONICAL_CONDITIONAL left=1 right=0 actual={log:.12} expected={:.12}",probability.ln());}
            actual_total+=log.exp();actual_log_mean+=log.exp()*log;expected_log_mean+=probability*probability.ln();
        }}}
        assert!((actual_total-1.0).abs()<8e-5,"conditional canonical mass: {actual_total}");
        assert!((actual_log_mean-expected_log_mean).abs()<8e-5,"canonical E log r: {actual_log_mean} != {expected_log_mean}");
        assert!(expected_log_mean < -1.0,"this fixture must have nonzero completion entropy");
        let expected_right:Vec<f64>=(0..17).map(|right|(0..17).map(|left|expected[left*17+right]).sum()).collect();
        let root_effect=(0..17).map(|right| {
            let marginal:f64=(0..17).map(|left|oracle[left*17+right]).sum();
            (marginal-expected_right[right]).abs()
        }).fold(0.0f64,f64::max);
        assert!(root_effect>1e-3,"observing slot zero must change the unknown slot through the shared root");
        println!("CANONICAL_LAW cases={checked} total={actual_total:.12} expected_log_r={expected_log_mean:.12} actual_log_r={actual_log_mean:.12} root_effect={root_effect:.12}");
    }
    #[test]
    fn count_completion_conditional_histogram_and_sampled_log_r_cube_cpu(){
        conditional_histogram(&Device::cpu());
    }

    #[test]
    #[ignore="Actual Vulkan/CUDA sampling admission; requires DRE_TEST_GPU=1"]
    fn canonical_completion_conditional_histogram_and_sampled_log_r_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        conditional_histogram(&dre_core::gpu_device());
    }
    fn conditional_histogram(device:&Device){
        let draws=2048;
        let (sample_step,sample_reference,keys,logical_ids,oracle)=oracle_fixture(draws,&device);
        let observed=|left:usize|left>0&&(left-1)&1==0;
        assert!((oracle.iter().sum::<f64>()-1.0).abs()<1e-12);
        let observed_mass:f64=oracle.iter().enumerate().filter(|(index,_)|observed(index/17)).map(|(_,p)|p).sum();
        let expected:Vec<_>=oracle.iter().enumerate().map(|(index,&p)|if observed(index/17){p/observed_mass}else{0.0}).collect();
        let expected_log_mean=expected.iter().filter(|&&p|p>0.0).map(|&p|p*p.ln()).sum::<f64>();
        let expected_right:Vec<f64>=(0..17).map(|right|(0..17).map(|left|expected[left*17+right]).sum()).collect();
        let (sample_gold,sample_bytes)=observed_boundary_event(draws,&sample_step.hidden.device());
        let completion=counted_completion(&sample_step,&sample_gold,&sample_bytes,&sample_reference,
            &keys,&logical_ids,0x51a7_932d,43).unwrap();
        let logs=completion.log_probability.to_data().try_to_vec_as::<f32>().unwrap();
        let mut counts=[0usize;17*17];let mut right_counts=[0usize;17];let mut empirical_log_mean=0.0;
        for row in 0..draws {
            let left=binary_code(completion.assignments[row*2].as_ref().unwrap());
            let right=binary_code(completion.assignments[row*2+1].as_ref().unwrap());
            assert!(observed(left));counts[left*17+right]+=1;right_counts[right]+=1;
            let log=logs[row] as f64;let expected_log=expected[left*17+right].ln();
            assert!((log-expected_log).abs()<8e-5*(1.0+expected_log.abs()),"sampled canonical log r differs from explicit root/path sum");
            empirical_log_mean+=log/draws as f64;
        }
        let joint_tv=counts.iter().zip(&expected).map(|(&count,&p)|(count as f64/draws as f64-p).abs()).sum::<f64>()/2.0;
        let unknown_tv=right_counts.iter().zip(&expected_right).map(|(&count,&p)|(count as f64/draws as f64-p).abs()).sum::<f64>()/2.0;
        assert!(joint_tv<0.17,"conditional whole-document histogram TV: {joint_tv}");
        assert!(unknown_tv<0.09,"unknown-slot conditional histogram TV: {unknown_tv}");
        assert!((empirical_log_mean-expected_log_mean).abs()<0.12,"sampled E log r: {empirical_log_mean} != {expected_log_mean}");
        println!("CANONICAL_SAMPLES draws={draws} joint_tv={joint_tv:.12} unknown_tv={unknown_tv:.12} expected_log_r={expected_log_mean:.12} empirical_log_r={empirical_log_mean:.12}");
    }
}

