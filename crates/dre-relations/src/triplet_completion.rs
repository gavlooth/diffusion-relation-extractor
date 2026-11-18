//! Detached whole-document clean draws and canonical variational completions.
use super::*;
use crate::field_state::FieldAssignment;
use crate::gpu_sampling::GpuJointSample;
use burn::tensor::{IndexingUpdateOp,activation::log_softmax};
use std::collections::{BTreeMap,BTreeSet};

#[derive(Debug,Clone)]
pub struct CleanCompletion {
    pub assignments:Vec<Option<FieldAssignment>>,
    pub complete_events:JointGoldEvents,
    pub byte_alternatives:Vec<Vec<[usize;4]>>,
    /// Canonical log P(X | B), with root and all encoding aliases integrated.
    pub log_probability:Tensor<2>,
}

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

fn mix(mut value:u64)->u64 {
    value=(value^(value>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value=(value^(value>>27)).wrapping_mul(0x94d049bb133111eb);
    value^(value>>31)
}
fn time_identity(times:&[usize;5])->usize {
    times.iter().fold(0x636c65616e74696du64,|key,&time|mix(key^time as u64)) as usize
}
/// Document-root identity of a set of (logical slot, field times) owners, in any order.
fn root_identity(mut identities:Vec<(usize,[usize;5])>)->u64 {
    identities.sort_unstable_by_key(|(slot,_)|*slot);
    identities.into_iter().fold(0x646f63726f6f7431u64,|hash,(slot,times)|mix(mix(hash^slot as u64)^time_identity(&times) as u64))
}
/// The root identity the full layout of `slots` IDs has when every field is at `time`, so a
/// scheduled subset draws the same document root as the full layout at that call (H048).
pub fn full_layout_root_identity(slots:usize,time:usize)->u64 {
    root_identity((0..slots).map(|slot|(slot,[time;5])).collect())
}

pub(super) struct CleanUniforms {
    documents:Tensor<2>,pub(super) slots:Tensor<3>,pub(super) bytes:Tensor<4>,events:Tensor<1>,byte_unions:Tensor<1>,
}

impl TripletStep {
    pub(super) fn clean_uniforms(&self,reference:&FieldReference,keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,purpose:usize,
        roots:Option<&[Vec<u64>]>)->Result<CleanUniforms,String> {
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;let device=self.hidden.device();
        if keys.len()!=batch||logical_ids.len()!=owners||self.noise_indices.len()!=owners {
            return Err("clean draw source/slot identity shape mismatch".into());
        }
        let documents=self.context.document_ranges.iter().map(|row|row.len()).max().unwrap_or(0).max(1);
        let mut roots_uniform=vec![0.0;batch*documents];let mut slots=vec![0.0;owners*5];
        let mut bytes=vec![0.0;owners*4];let mut events=vec![0.0;owners];let mut byte_unions=events.clone();
        for row in 0..batch {
            if keys[row].len()!=self.context.document_ranges[row].len() {return Err("clean draw document keys differ from source".into());}
            for (document,&key) in keys[row].iter().enumerate() {
                let mut identities=Vec::new();
                for query in 0..queries {
                    let owner=row*queries+query;
                    if reference.owner_document(owner)!=self.context.slot_documents[row][query].map(|doc|(row,doc)) {
                        return Err("clean draw reference differs from source documents".into());
                    }
                    if self.context.slot_documents[row][query]!=Some(document) {continue;}
                    if reference.logical_slot(owner)!=Some(logical_ids[owner]) {return Err("clean draw logical slot differs from reference".into());}
                    let times=self.noise_indices[owner];let identity=time_identity(&times);
                    identities.push((logical_ids[owner],times));
                    for field in 0..5 {
                        slots[owner*5+field]=indexed_uniform(seed,key,purpose,logical_ids[owner],times[field],field+1);
                    }
                    for field in 0..4 {
                        bytes[owner*4+field]=indexed_uniform(seed,key,purpose,logical_ids[owner],times[field+1],field+8);
                    }
                    events[owner]=indexed_uniform(seed,key,purpose,logical_ids[owner],identity,16);
                    byte_unions[owner]=indexed_uniform(seed,key,purpose,logical_ids[owner],identity,17);
                }
                let identity=match roots {
                    Some(roots)=>*roots.get(row).and_then(|row|row.get(document)).ok_or("clean draw root identity missing for a document")?,
                    None=>root_identity(identities),
                };
                roots_uniform[row*documents+document]=indexed_uniform(seed,key,purpose,0,identity as usize,0);
            }
        }
        Ok(CleanUniforms {documents:float(roots_uniform,[batch,documents],&device),slots:float(slots,[batch,queries,5],&device),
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
                            return self.context.endpoints(row,document,raw);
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

    fn conditional_byte_union(&self,gold:&JointGoldEvents,alternatives:&[Vec<[usize;4]>],selected:Tensor<1,Int>,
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

    fn complete_raw_events(&self,assignments:&[Option<FieldAssignment>],reference:&FieldReference)
        ->Result<(JointGoldEvents,Vec<Vec<[usize;4]>>),String> {
        let mut rows=EventRows::new();let mut known=Vec::new();let mut groups=0;
        for (owner,assignment) in assignments.iter().enumerate() {
            let Some(assignment)=assignment else {continue;};let group=groups;groups+=1;
            if assignment.relation==self.no_relation {
                known.extend([true,false,false,false,false]);
                rows.entry((group,owner,[self.no_relation as i64,0,0,0,0])).or_default().insert([0;4]);continue;
            }
            known.extend([true;5]);
            let indices:Vec<_>=assignment.endpoints.iter().map(|&endpoint|reference.canonical_index(owner,endpoint)
                .ok_or_else(||"completion endpoint outside canonical support".to_string())).collect::<Result<_,_>>()?;
            let aliases:[&[PointerEndpoint];4]=std::array::from_fn(|field|reference.aliases(owner,indices[field]));
            if aliases.iter().any(|aliases|aliases.is_empty()) {return Err("active completion endpoint has no source alias".into());}
            for &ss in aliases[0] {for &se in aliases[1] {for &os in aliases[2] {for &oe in aliases[3] {
                let endpoints=[ss,se,os,oe];
                let tuple=[assignment.relation as i64,ss.token as i64,se.token as i64,os.token as i64,oe.token as i64];
                rows.entry((group,owner,tuple)).or_default().insert(endpoints.map(|endpoint|endpoint.byte_offset));
            }}}}
        }
        assemble_events(rows,known,groups,None,&self.hidden.device())
    }

    pub fn sample_clean(&self,reference:&FieldReference,keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,purpose:usize)
        ->Result<Vec<Option<FieldAssignment>>,String> {
        self.sample_clean_rooted(reference,keys,logical_ids,seed,purpose,None)
    }
    /// `roots[row][document]` replaces the document-root identity hashed from the current owners
    /// (H048: a scheduled slot set keys its root by the full layout, `full_layout_root_identity`).
    pub fn sample_clean_rooted(&self,reference:&FieldReference,keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,purpose:usize,
        roots:Option<&[Vec<u64>]>)->Result<Vec<Option<FieldAssignment>>,String> {
        let own=self.read_only_own();let uniforms=own.clean_uniforms(reference,keys,logical_ids,seed,purpose,roots)?;
        let sample=own.sampling_source.sample_joint(own.prepared(),own.byte_projection(),&own.context,own.byte_log_evidence.as_ref(),
            &uniforms.documents,&uniforms.slots,&uniforms.bytes,own.no_relation);
        own.clean_assignments(sample,reference)
    }

    pub fn complete_conditioned(&self,gold:&JointGoldEvents,bytes:&[Vec<[usize;4]>],reference:&FieldReference,
        keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,purpose:usize)->Result<CleanCompletion,String> {
        let own=self.read_only_own();let (gold,bytes)=own.canonical_raw_events(gold,bytes)?;
        let factors=own.raw_log_factors(&gold,&bytes);let prepared=own.prepared();
        let observed_nll=prepared.joint_event_nll_with_log_factors(&gold,&factors);
        let values=dre_core::profile::host_readback("completion_observed_nll",||observed_nll.to_data().try_to_vec_as::<f32>())
            .map_err(|error|format!("completion event likelihood: {error:?}"))?;
        if values.iter().any(|value|!value.is_finite()) {return Err("observed document event has zero or nonfinite conditional probability".into());}
        let uniforms=own.clean_uniforms(reference,keys,logical_ids,seed,purpose,None)?;
        let (draws,selected)=prepared.sample_event(&gold,&factors,&uniforms.documents,&uniforms.slots,&uniforms.events);
        let mut sample=own.sampling_source.sample_joint_bytes(&draws,own.byte_projection(),&own.context,
            &uniforms.bytes,own.byte_log_evidence.as_ref(),own.no_relation);
        let (bytes,valid)=own.conditional_byte_union(&gold,&bytes,selected,sample.bytes,uniforms.byte_unions)?;
        let [batch,queries,_]=sample.valid.dims();sample.bytes=bytes;sample.valid=sample.valid.bool_and(valid.reshape([batch,queries,1]));
        let assignments=own.clean_assignments(sample,reference)?;
        let (complete_events,byte_alternatives)=own.complete_raw_events(&assignments,reference)?;
        let complete_nll=prepared.joint_event_nll_with_log_factors(&complete_events,&own.raw_log_factors(&complete_events,&byte_alternatives));
        let log_probability=observed_nll-complete_nll;
        let values=dre_core::profile::host_readback("completion_canonical_log_probability",||log_probability.to_data().try_to_vec_as::<f32>())
            .map_err(|error|format!("canonical completion probability: {error:?}"))?;
        if values.iter().any(|value|!value.is_finite()||*value>crate::joint_circuit::EVENT_NLL_ROUNDOFF_TOLERANCE as f32) {
            return Err("canonical completion probability is nonfinite or exceeds one".into());
        }
        Ok(CleanCompletion {assignments,complete_events,byte_alternatives,log_probability})
    }
}

/// Largest EMPTY log weight. Beyond e^30 the f32 leaf potentials cannot resolve a further
/// change; documents whose cap is below the count reachable here stop at the limit and are
/// reported as clamped with their achieved count.
pub const UNKNOWN_TILT_LIMIT:f64=30.0;

/// One document's exact expected-count brake on its unlabelled slots (H047).
#[derive(Debug,Clone,PartialEq)]
pub struct UnknownCountDocument {
    pub row:usize,pub document:usize,pub unknown_slots:usize,
    /// Expected positive (non-EMPTY) unlabelled slots under P(X | H, C, B), before the tilt.
    pub untilted_positives:f64,
    /// Largest admitted expected number of positive unlabelled slots.
    pub cap_positives:f64,
    /// Log weight (>= 0) multiplying each unlabelled slot's EMPTY value.
    pub empty_log_weight:f64,
    /// Expected positive unlabelled slots under the tilted law.
    pub tilted_positives:f64,
    pub clamped:bool,
}

/// Per-document dual solution and the relation-leaf log weights that realize it.
#[derive(Debug,Clone)]
pub struct UnknownCountTilt {
    pub documents:Vec<UnknownCountDocument>,
    /// `[B,Q,R]`: `empty_log_weight` at (unlabelled slot, EMPTY), zero elsewhere.
    pub weights:Tensor<3>,
}

fn log_add(a:f64,b:f64)->f64 {
    let high=a.max(b);if high==f64::NEG_INFINITY {return high;}
    high+((a-high).exp()+(b-high).exp()).ln()
}
/// log(1 - e^x) for x <= 0.
fn log_one_minus_exp(x:f64)->f64 {
    if x>=0.0 {f64::NEG_INFINITY} else if x> -std::f64::consts::LN_2 {(-x.exp_m1()).ln()} else {(-x.exp()).ln_1p()}
}

/// Expected positive unlabelled slots when each slot's EMPTY value is weighted by e^λ.
/// `root` holds log P(z | H, C) + log P(B | z) for every shared-root state z (unnormalized);
/// `empty` holds log P(X_s = EMPTY | z, H, C) row-major `[slot][z]`. Given the root, slots are
/// independent, so the tilt multiplies each slot's root-conditional mass by
/// 1 - e_s(z) + e^λ e_s(z) and reweights the root accordingly.
pub fn tilted_unknown_positives(root:&[f64],empty:&[f64],lambda:f64)->f64 {
    let states=root.len();assert!(states>0&&empty.len()%states==0,"root-conditional EMPTY table matches the root");
    let mut scores=root.to_vec();let mut positives=vec![0.0;states];
    for slot in empty.chunks_exact(states) {
        for z in 0..states {
            let mass=log_add(log_one_minus_exp(slot[z]),lambda+slot[z]);
            scores[z]+=mass;positives[z]+=(log_one_minus_exp(slot[z])-mass).exp();
        }
    }
    let high=scores.iter().copied().fold(f64::NEG_INFINITY,f64::max);
    if high==f64::NEG_INFINITY {return f64::NAN;}
    let weights=scores.iter().map(|score|(score-high).exp()).collect::<Vec<_>>();
    let total:f64=weights.iter().sum();
    weights.iter().zip(&positives).map(|(weight,positives)|weight*positives).sum::<f64>()/total
}

/// The expected positive count is minus the derivative of a log partition in λ, so it falls
/// monotonically in λ. One-sided I-projection onto {E[#positive] <= cap}: λ = 0 when the
/// untilted law already meets the cap, otherwise bisection finds the unique λ in (0, limit]
/// that meets it, or the limit (clamped) when even e^limit leaves more positives.
pub fn solve_unknown_empty_log_weight(root:&[f64],empty:&[f64],cap:f64)->Result<(f64,f64,bool),String> {
    if !cap.is_finite()||cap<0.0 {return Err(format!("unlabelled positive cap {cap} is not a nonnegative count"));}
    let at=|lambda|tilted_unknown_positives(root,empty,lambda);
    let (untilted,limit)=(at(0.0),at(UNKNOWN_TILT_LIMIT));
    if !untilted.is_finite()||!limit.is_finite() {return Err("undefined root posterior for the unlabelled-slot tilt".into());}
    if untilted<=cap {return Ok((0.0,untilted,false));}
    if limit>cap {return Ok((UNKNOWN_TILT_LIMIT,limit,true));}
    let (mut left,mut right)=(0.0,UNKNOWN_TILT_LIMIT);
    for _ in 0..200 {
        let middle=0.5*(left+right);
        if at(middle)>cap {left=middle;} else {right=middle;}
        if right-left<1e-12 {break;}
    }
    let lambda=0.5*(left+right);Ok((lambda,at(lambda),false))
}

impl TripletStep {
    /// Exact expected-count brake on the unlabelled slots (H047). `caps` maps (row, document)
    /// to the largest admitted expected number of positive unlabelled slots; documents absent
    /// from `caps`, without unlabelled slots or already below their cap keep weight zero. The
    /// root posterior conditions on the observed event B, so the returned law is
    /// P(X | H, C, B) e^{λ #EMPTY(U)} normalized, with λ >= 0 per document.
    pub fn unknown_count_tilt(&self,gold:&JointGoldEvents,bytes:&[Vec<[usize;4]>],
        caps:&BTreeMap<(usize,usize),f64>)->Result<UnknownCountTilt,String> {
        let own=self.read_only_own();let device=own.hidden.device();
        let [batch,queries,_]=own.hidden.dims();let classes=own.relation_logits.dims()[2];
        let mut owner_groups=BTreeMap::<usize,usize>::new();
        for (event,&owner) in gold.queries().iter().enumerate() {
            let group=gold.alternative_groups()[event] as usize;
            if *owner_groups.entry(owner as usize).or_insert(group)!=group {return Err("one slot owns several observed groups".into());}
        }
        let mut unknown=BTreeMap::<(usize,usize),Vec<usize>>::new();
        for row in 0..batch {for query in 0..queries {
            let Some(document)=own.context.slot_documents[row][query] else {continue;};
            let owner=row*queries+query;
            if caps.contains_key(&(row,document))&&!owner_groups.contains_key(&owner) {unknown.entry((row,document)).or_default().push(owner);}
        }}
        let owners=unknown.values().flatten().copied().collect::<Vec<_>>();
        let mut weights=vec![0.0f32;batch*queries*classes];
        if owners.is_empty() {
            return Ok(UnknownCountTilt {documents:Vec::new(),weights:Tensor::from_data(TensorData::new(weights,[batch,queries,classes]),&device)});
        }
        let read=|tensor:Tensor<2>,name|dre_core::profile::host_readback(name,||tensor.to_data().try_to_vec_as::<f32>())
            .map_err(|error|format!("unlabelled tilt {name}: {error:?}"));
        let empty_events=JointGoldEvents::from_host(owners.iter().map(|&owner|owner as i64).collect(),
            owners.iter().flat_map(|_|[own.no_relation as i64,0,0,0,0]).collect(),(0..owners.len() as i64).collect(),
            [true,false,false,false,false].repeat(owners.len()),owners.len(),&device);
        let empty=read(own.raw_event_root_log_ratios(&empty_events,&vec![vec![[0;4]];owners.len()]),"empty_root_ratios")?;
        let observed=if gold.groups==0 {Vec::new()} else {read(own.raw_event_root_log_ratios(gold,bytes),"observed_root_ratios")?};
        let posterior=own.prepared().root_log_posterior();let [_,capacity,states]=posterior.dims();
        let posterior=read(posterior.reshape([batch*capacity,states]),"root_posterior")?;
        let mut documents=Vec::with_capacity(unknown.len());let mut index=0;
        for (&(row,document),slots) in &unknown {
            let position=row*capacity+document;
            let mut root=posterior[position*states..(position+1)*states].iter().map(|&x|f64::from(x)).collect::<Vec<_>>();
            for (&owner,&group) in &owner_groups {
                if owner/queries!=row||own.context.slot_documents[row][owner%queries]!=Some(document) {continue;}
                for z in 0..states {root[z]+=f64::from(observed[group*states+z]);}
            }
            let table=empty[index*states..(index+slots.len())*states].iter().map(|&x|f64::from(x).min(0.0)).collect::<Vec<_>>();
            index+=slots.len();
            let cap=caps[&(row,document)];
            let untilted=tilted_unknown_positives(&root,&table,0.0);
            let (lambda,tilted,clamped)=solve_unknown_empty_log_weight(&root,&table,cap)?;
            for &owner in slots {weights[owner*classes+own.no_relation]=lambda as f32;}
            documents.push(UnknownCountDocument {row,document,unknown_slots:slots.len(),untilted_positives:untilted,
                cap_positives:cap,empty_log_weight:lambda,tilted_positives:tilted,clamped});
        }
        Ok(UnknownCountTilt {documents,weights:Tensor::from_data(TensorData::new(weights,[batch,queries,classes]),&device)})
    }

    /// The same detached step with its relation leaf multiplied by `weights` (log scale).
    /// Endpoint and initial-state messages are reused; relation emissions, slot masses and
    /// the document partition are rebuilt, so every query and draw uses the tilted law.
    pub fn with_relation_log_weights(&self,weights:Tensor<3>)->TripletStep {
        let own=self.read_only_own();let mut tilted=own.clone();
        let circuit=own.circuit.weighted(&[Some(weights),None,None,None,None],own.no_relation);
        let prepared=circuit.prepared_relation_fork(own.prepared());
        tilted.circuit=circuit;tilted.prepared=OnceLock::from(Arc::new(prepared));
        tilted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dre_core::DocumentLayout;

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
            evidence_strengths:Tensor::zeros([1,2,5],&device),visibility:Tensor::zeros([1,2,5],&device),
            context:context.clone(),byte_log_evidence:None,sampling_source,noise_indices:vec![[TRIPLET_STEPS;5];2],
            canonical_supplied:None,flow_reference:None,flow_relation_supports:None,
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
        let completion=step.complete_conditioned(&gold,&bytes,&reference,&keys,&logical_ids,7,43).unwrap();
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
        let completion=step.complete_conditioned(&gold,&bytes,&reference,&keys,&logical_ids,17,43).unwrap();
        let first=completion.assignments[0].as_ref().unwrap();
        let raw=first.endpoints.map(|endpoint|step.context.raw_offset(0,endpoint).unwrap());
        assert!([[0,1,0,1],[1,2,1,2]].contains(&raw),"correlated byte alternatives must not factorize: {raw:?}");
        let unknown=completion.assignments[1].as_ref().unwrap();
        let mut expected=-2.0f64.ln()-3.0f64.ln();
        if unknown.relation!=0 {for &endpoint in &unknown.endpoints {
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
        let completion=step.complete_conditioned(&gold,&[vec![[0;4]]],&reference,&keys,&logical_ids,31,43).unwrap();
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
        let assignments=step.sample_clean(&reference,&keys,&logical_ids,57,45).unwrap();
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
        assert!(step.complete_conditioned(&gold,&[vec![[0;4]]],&reference,&keys,&logical_ids,61,43).is_err());
    }

    fn oracle_fixture(rows:usize,device:&Device)->(TripletStep,FieldReference,Vec<Vec<u64>>,Vec<usize>,Vec<f64>) {
        let (circuit,context,plan,oracle)=crate::joint_circuit::canonical_completion_fixture(rows,device);
        let byte_queries=std::array::from_fn(|_|Tensor::zeros([rows,2,2],device));
        let projection=GpuByteProjection::new(&byte_queries,&context);
        let step=TripletStep {
            circuit,supplied:CircuitEvidence::empty(rows,2,device),relations:Tensor::zeros([2,2],device),
            hidden:Tensor::zeros([rows,2,2],device),relation_logits:Tensor::zeros([rows,2,2],device),
            token_logits:std::array::from_fn(|_|Tensor::zeros([rows,2,3],device)),byte_queries,
            evidence_strengths:Tensor::zeros([rows,2,5],device),visibility:Tensor::zeros([rows,2,5],device),
            context:context.clone(),byte_log_evidence:None,
            sampling_source:Arc::new(GpuSamplingSource::new(&context,None).unwrap()),noise_indices:vec![[TRIPLET_STEPS;5];rows*2],
            canonical_supplied:None,flow_reference:None,flow_relation_supports:None,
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
        let pairs=(0..17).filter(|&left|observed(left))
            .flat_map(|left|(0..17).map(move|right|(left,right))).collect::<Vec<_>>();
        let device=Device::cpu();
        let (step,reference,_,_,oracle)=oracle_fixture(pairs.len(),&device);
        assert!((oracle.iter().sum::<f64>()-1.0).abs()<1e-12);
        let observed_mass: f64=oracle.iter().enumerate().filter(|(index,_)|observed(index/17)).map(|(_,p)|p).sum();
        let expected:Vec<_>=oracle.iter().enumerate().map(|(index,&p)|if observed(index/17){p/observed_mass}else{0.0}).collect();
        let (gold,bytes)=observed_boundary_event(pairs.len(),&device);
        let observed_nll=step.prepared().joint_event_nll_with_log_factors(&gold,&step.raw_log_factors(&gold,&bytes));
        let assignments=pairs.iter().flat_map(|&(left,right)|[binary_assignment(left),binary_assignment(right)]).collect::<Vec<_>>();
        let (full,full_bytes)=step.complete_raw_events(&assignments,&reference).unwrap();
        let full_nll=step.prepared().joint_event_nll_with_log_factors(&full,&step.raw_log_factors(&full,&full_bytes));
        let logs=(observed_nll-full_nll).to_data().try_to_vec_as::<f32>().unwrap();
        let mut actual_total=0.0;let mut actual_log_mean=0.0;let mut expected_log_mean=0.0;
        let mut checked=0;
        for left in 0..17 {if observed(left) {for right in 0..17 {
            let probability=expected[left*17+right];assert!(probability>0.0);
            let log=logs[checked] as f64;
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
    fn unknown_count_tilt_matches_exact_tilted_conditional_cube_cpu() {
        let observed=|left:usize|left>0&&(left-1)&1==0;
        let pairs=(0..17).filter(|&left|observed(left))
            .flat_map(|left|(0..17).map(move|right|(left,right))).collect::<Vec<_>>();
        let device=Device::cpu();
        let (step,reference,keys,logical_ids,oracle)=oracle_fixture(pairs.len(),&device);
        let mass:f64=oracle.iter().enumerate().filter(|(index,_)|observed(index/17)).map(|(_,p)|p).sum();
        let conditional:Vec<_>=oracle.iter().enumerate().map(|(index,&p)|if observed(index/17){p/mass}else{0.0}).collect();
        let untilted:f64=conditional.iter().enumerate().filter(|(index,_)|index%17!=0).map(|(_,p)|p).sum();
        let (gold,bytes)=observed_boundary_event(pairs.len(),&device);
        let assignments=pairs.iter().flat_map(|&(left,right)|[binary_assignment(left),binary_assignment(right)]).collect::<Vec<_>>();
        // One cap below the untilted count (brake) and one above it (law unchanged, λ = 0).
        for cap in [untilted/3.0,untilted+(1.0-untilted)/2.0] {
            let caps=(0..pairs.len()).map(|row|((row,0),cap)).collect::<BTreeMap<_,_>>();
            let tilt=step.unknown_count_tilt(&gold,&bytes,&caps).unwrap();
            assert_eq!(tilt.documents.len(),pairs.len());
            let lambda=tilt.documents[0].empty_log_weight;
            for document in &tilt.documents {
                assert_eq!(document.unknown_slots,1);assert!(!document.clamped);
                assert!((document.untilted_positives-untilted).abs()<1e-4,"untilted {} != {untilted}",document.untilted_positives);
                assert!((document.tilted_positives-cap.min(document.untilted_positives)).abs()<1e-9);
                assert!((document.empty_log_weight-lambda).abs()<1e-3);
            }
            assert_eq!(lambda==0.0,cap>=untilted,"the brake acts only above the cap");
            let weight=|right:usize|if right==0 {lambda.exp()} else {1.0};
            let normalizer:f64=conditional.iter().enumerate().map(|(index,&p)|p*weight(index%17)).sum();
            let expected:Vec<_>=conditional.iter().enumerate().map(|(index,&p)|p*weight(index%17)/normalizer).collect();
            let oracle_positives:f64=expected.iter().enumerate().filter(|(index,_)|index%17!=0).map(|(_,p)|p).sum();
            assert!((oracle_positives-cap.min(untilted)).abs()<1e-4,"solver root model {cap} differs from the exact tilted law {oracle_positives}");
            let tilted=step.with_relation_log_weights(tilt.weights.clone());
            let observed_nll=tilted.prepared().joint_event_nll_with_log_factors(&gold,&tilted.raw_log_factors(&gold,&bytes));
            let (full,full_bytes)=tilted.complete_raw_events(&assignments,&reference).unwrap();
            let full_nll=tilted.prepared().joint_event_nll_with_log_factors(&full,&tilted.raw_log_factors(&full,&full_bytes));
            let logs=(observed_nll-full_nll).to_data().try_to_vec_as::<f32>().unwrap();
            let mut total=0.0;
            for (row,&(left,right)) in pairs.iter().enumerate() {
                let probability=expected[left*17+right];let log=f64::from(logs[row]);
                assert!((log-probability.ln()).abs()<8e-5*(1.0+probability.ln().abs()),
                    "tilted conditional ({left},{right}): {log} != {}",probability.ln());
                total+=log.exp();
            }
            assert!((total-1.0).abs()<8e-5,"tilted canonical mass {total}");
            let completion=tilted.complete_conditioned(&gold,&bytes,&reference,&keys,&logical_ids,0x51a7,43).unwrap();
            let sampled=completion.log_probability.to_data().try_to_vec_as::<f32>().unwrap();
            for row in 0..pairs.len() {
                let left=binary_code(completion.assignments[row*2].as_ref().unwrap());
                let right=binary_code(completion.assignments[row*2+1].as_ref().unwrap());
                assert!(observed(left));let probability=expected[left*17+right];
                assert!((f64::from(sampled[row])-probability.ln()).abs()<8e-5*(1.0+probability.ln().abs()),
                    "sampled tilted log r differs from the exact tilted law");
            }
            println!("UNKNOWN_TILT cap={cap:.9} untilted={untilted:.9} lambda={lambda:.9} oracle={oracle_positives:.9}");
        }
    }

    #[test]
    fn unknown_count_solver_is_monotone_and_matches_enumeration_cpu() {
        // Two root states, three slots with distinct root-conditional EMPTY probabilities.
        let root=[0.3f64.ln(),0.7f64.ln()];
        let empty=[[0.9,0.2],[0.5,0.6],[0.99,0.7]];
        let table=empty.iter().flat_map(|slot|slot.map(f64::ln)).collect::<Vec<_>>();
        for lambda in [-3.0,-0.5,0.0,0.7,4.0] {
            let (mut numerator,mut denominator)=(0.0,0.0);
            for z in 0..2 {for code in 0..8usize {
                let mut weight=root[z].exp();let mut positives=0.0;
                for (slot,probabilities) in empty.iter().enumerate() {
                    if code>>slot&1==1 {weight*=probabilities[z]*f64::exp(lambda);} else {weight*=1.0-probabilities[z];positives+=1.0;}
                }
                numerator+=weight*positives;denominator+=weight;
            }}
            let actual=tilted_unknown_positives(&root,&table,lambda);
            assert!((actual-numerator/denominator).abs()<1e-12,"lambda {lambda}: {actual} != {}",numerator/denominator);
        }
        let mut previous=f64::INFINITY;
        for step in -60..=60 {let value=tilted_unknown_positives(&root,&table,f64::from(step)*0.5);assert!(value<=previous+1e-15);previous=value;}
        let (lambda,achieved,clamped)=solve_unknown_empty_log_weight(&root,&table,0.4).unwrap();
        assert!(!clamped&&(achieved-0.4).abs()<1e-9&&lambda>0.0);
        let untilted=tilted_unknown_positives(&root,&table,0.0);
        assert_eq!(solve_unknown_empty_log_weight(&root,&table,untilted+0.5).unwrap(),(0.0,untilted,false),"below the cap the law is unchanged");
        let (lambda,achieved,clamped)=solve_unknown_empty_log_weight(&root,&table,0.0).unwrap();
        assert!(clamped&&lambda==UNKNOWN_TILT_LIMIT&&achieved>0.0,"a zero cap stops at the limit with its achieved count reported");
        assert!(solve_unknown_empty_log_weight(&root,&table,-1.0).is_err());
    }

    #[test]
    #[ignore="Actual Vulkan/CUDA sampling admission; requires DRE_TEST_GPU=1"]
    fn canonical_completion_conditional_histogram_and_sampled_log_r_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device();
        let draws=2048;
        let (sample_step,sample_reference,keys,logical_ids,oracle)=oracle_fixture(draws,&device);
        let observed=|left:usize|left>0&&(left-1)&1==0;
        assert!((oracle.iter().sum::<f64>()-1.0).abs()<1e-12);
        let observed_mass:f64=oracle.iter().enumerate().filter(|(index,_)|observed(index/17)).map(|(_,p)|p).sum();
        let expected:Vec<_>=oracle.iter().enumerate().map(|(index,&p)|if observed(index/17){p/observed_mass}else{0.0}).collect();
        let expected_log_mean=expected.iter().filter(|&&p|p>0.0).map(|&p|p*p.ln()).sum::<f64>();
        let expected_right:Vec<f64>=(0..17).map(|right|(0..17).map(|left|expected[left*17+right]).sum()).collect();
        let (sample_gold,sample_bytes)=observed_boundary_event(draws,&sample_step.hidden.device());
        let completion=sample_step.complete_conditioned(&sample_gold,&sample_bytes,&sample_reference,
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

