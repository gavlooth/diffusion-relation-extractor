//! H049 count node on a denoiser step (design §23): host readback of the count node's slot
//! inputs and the clean draw given each document's jointly drawn (root, count).
use super::*;
use crate::count_node::{CountInputs,CountPosterior};
use crate::field_state::FieldAssignment;

/// One document's count-node slot inputs, materialised slots in logical order.
#[derive(Debug,Clone,PartialEq)]
pub struct CountSlots {
    /// log π(z).
    pub root:Vec<f64>,
    /// `[M][Z]` positive and EMPTY masses (`PreparedSharedRoot::count_slot_masses`).
    pub positive:Vec<Vec<f64>>,
    pub empty:Vec<Vec<f64>>,
    /// Owner index of each materialised slot.
    pub owners:Vec<usize>,
    /// log factor of an unmaterialised slot (`CountInputs::unmaterialised`).
    pub unmaterialised:f64,
}
impl CountSlots {
    /// Count-node inputs with this document's count law and count evidence.
    pub fn inputs(&self,kappa:Vec<Vec<f64>>,count_evidence:Vec<f64>)->Result<CountInputs,String> {
        let inputs=CountInputs {root:self.root.clone(),kappa,count_evidence,positive:self.positive.clone(),empty:self.empty.clone(),
            unmaterialised:self.unmaterialised};
        inputs.validate()?;Ok(inputs)
    }
}

fn host<const D:usize>(name:&'static str,value:Tensor<D>)->Result<Vec<f32>,String> {
    dre_core::profile::host_readback(name,||value.inner().to_data().try_to_vec_as::<f32>()).map_err(|error|format!("{name}: {error:?}"))
}

impl TripletStep {
    /// Materialised slots of every document, `[row][document]`, in logical order. Their logical
    /// IDs must be exactly 0..M: slots above the count state's mode carry no state.
    pub fn count_slots(&self,reference:&FieldReference,logical_ids:&[usize])->Result<Vec<Vec<CountSlots>>,String> {
        let own=self.read_only_own();let prepared=own.prepared();
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;
        if logical_ids.len()!=owners {return Err("count readout needs one logical ID per owner".into());}
        let (positive,empty)=prepared.count_slot_masses();
        let roots=prepared.root_states();
        let (positive,empty,prior)=(host("count_positive",positive)?,host("count_empty",empty)?,host("count_root_prior",prepared.root_log_prior())?);
        let documents=self.context.document_ranges.iter().map(|row|row.len()).max().unwrap_or(0).max(1);
        // A supplied inventory with no span leaves no legal positive assignment: C = 0.
        let legal=|row:usize,document:usize|own.supplied_spans.as_ref().is_none_or(|supplied|!supplied.spans[row][document].is_empty());
        let mut result=(0..batch).map(|row|(0..self.context.document_ranges[row].len()).map(|document|CountSlots {
            root:prior[(row*documents+document)*roots..(row*documents+document+1)*roots].iter().map(|&v|f64::from(v)).collect(),
            positive:Vec::new(),empty:Vec::new(),owners:Vec::new(),
            unmaterialised:if legal(row,document) {0.0} else {f64::NEG_INFINITY}}).collect::<Vec<_>>()).collect::<Vec<_>>();
        let mut slots=vec![Vec::new();batch*documents];
        for owner in 0..owners {
            let Some((row,document))=reference.owner_document(owner) else {continue;};
            if reference.materialised().is_some_and(|flags|!flags[owner]) {continue;}
            slots[row*documents+document].push((logical_ids[owner],owner));
        }
        for (cell,mut list) in slots.into_iter().enumerate() {
            if list.is_empty() {continue;}
            list.sort_unstable();
            if list.iter().enumerate().any(|(index,&(id,_))|id!=index) {return Err("materialised slots must be the logical prefix 0..M".into());}
            let document=&mut result[cell/documents][cell%documents];
            for (_,owner) in list {
                let row=|values:&[f32]|values[owner*roots..(owner+1)*roots].iter().map(|&v|f64::from(v)).collect::<Vec<_>>();
                document.positive.push(row(&positive));document.empty.push(row(&empty));document.owners.push(owner);
            }
        }
        Ok(result)
    }

    /// Clean draw given each document's (root, count) from the count node: slots with logical
    /// ID below the count draw a positive tuple from their root-conditional positive leaf;
    /// all other slots are EMPTY. `choices[row][document] = (z, C)`. Unmaterialised slots below
    /// C must be present in this step (phase 2).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_clean_counted(&self,reference:&FieldReference,choices:&[Vec<(usize,usize)>],keys:&[Vec<u64>],
        logical_ids:&[usize],seed:u64,purpose:usize)->Result<Vec<Option<FieldAssignment>>,String> {
        self.counted_draw(reference,choices,None,keys,logical_ids,seed,purpose)
    }

    /// H049 canonical completion r(X) = P(X | H, B) (design §23, partial documents): given each
    /// document's (z, C) drawn from w(z, C) ∝ π_z κ_z(C) 1[C ≥ L] Π_{i<L} p_i(B_i | z, H, pos), every
    /// evented (gold-prefix) slot draws from its event-restricted positive leaf given z, the other
    /// slots below C from root z's positive leaves, and slots at or above C are EMPTY.
    #[allow(clippy::too_many_arguments)]
    pub fn complete_counted(&self,gold:&JointGoldEvents,bytes:&[Vec<[usize;4]>],reference:&FieldReference,
        choices:&[Vec<(usize,usize)>],keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,purpose:usize)
        ->Result<Vec<Option<FieldAssignment>>,String> {
        self.counted_draw(reference,choices,Some((gold,bytes)),keys,logical_ids,seed,purpose)
    }

    /// Complete raw events (every legal alias) of the positive assignments, one group per
    /// positive owner in owner order; EMPTY and absent owners have none.
    pub fn positive_raw_events(&self,assignments:&[Option<FieldAssignment>],reference:&FieldReference)
        ->Result<(JointGoldEvents,Vec<Vec<[usize;4]>>),String> {
        let positive=assignments.iter().map(|assignment|assignment.clone().filter(|assignment|assignment.relation!=self.no_relation)).collect::<Vec<_>>();
        self.read_only_own().complete_raw_events(&positive,reference)
    }

    /// Count-node Eq.(9) flows (design §23): `seeds` cover the per-slot masses, `events` are raw
    /// event sets with their `[groups, Z, 1]` seeds per channel.
    #[allow(clippy::type_complexity)]
    pub fn count_flows(&self,seeds:&crate::joint_circuit::CountFlowSeeds,
        events:&[(&JointGoldEvents,&[Vec<[usize;4]>],[Option<Tensor<3>>;2])])->Result<crate::joint_circuit::LogCircuitFlows,String> {
        let own=self.read_only_own();
        let events=events.iter().map(|(gold,bytes,seeds)|{
            let (gold,bytes)=own.canonical_raw_events(gold,bytes)?;
            let factors=own.raw_log_factors(&gold,&bytes);
            Ok((gold,factors,seeds.clone()))
        }).collect::<Result<Vec<_>,String>>()?;
        Ok(own.prepared().count_flows(seeds,&events))
    }

    #[allow(clippy::too_many_arguments)]
    fn counted_draw(&self,reference:&FieldReference,choices:&[Vec<(usize,usize)>],gold:Option<(&JointGoldEvents,&[Vec<[usize;4]>])>,
        keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,purpose:usize)->Result<Vec<Option<FieldAssignment>>,String> {
        let own=self.read_only_own();
        let [batch,queries,_]=self.hidden.dims();
        let documents=self.context.document_ranges.iter().map(|row|row.len()).max().unwrap_or(0).max(1);
        if choices.len()!=batch||choices.iter().zip(self.context.document_ranges.iter()).any(|(row,ranges)|row.len()!=ranges.len()) {
            return Err("count choices need one (root, count) per document".into());
        }
        let mut roots=vec![0;batch*documents];
        for (row,list) in choices.iter().enumerate() {for (document,&(z,_)) in list.iter().enumerate() {roots[row*documents+document]=z;}}
        let mut present=vec![0usize;batch*documents];
        for owner in 0..batch*queries {
            if let Some((row,document))=reference.owner_document(owner) {
                if logical_ids[owner]<choices[row][document].1 {present[row*documents+document]+=1;}
            }
        }
        for (row,list) in choices.iter().enumerate() {for (document,&(_,count)) in list.iter().enumerate() {
            if present[row*documents+document]!=count {return Err(format!("count draw {count} needs slots 0..{count} in the call"));}
        }}
        let uniforms=own.clean_uniforms(reference,keys,logical_ids,seed,purpose)?;
        let prepared=own.prepared();
        let mut draws=prepared.sample_positive_given_roots(&roots,&uniforms.slots,own.no_relation);
        let evented=match gold {
            Some((gold,bytes)) if gold.groups>0=>{
                let (gold,bytes)=own.canonical_raw_events(gold,bytes)?;
                let factors=own.raw_log_factors(&gold,&bytes);
                let (event_draws,selected)=prepared.sample_event_given_roots(&gold,&factors,&roots,&uniforms.slots,&uniforms.events);
                let mut owners=vec![false;batch*queries];
                for &owner in gold.queries() {owners[owner as usize]=true;}
                for (owner,&evented) in owners.iter().enumerate() {
                    if evented&&reference.owner_document(owner).is_none_or(|(row,document)|logical_ids[owner]>=choices[row][document].1) {
                        return Err("a gold event lies outside its document's drawn count".into());
                    }
                }
                let device=draws.valid.device();
                let mask=boolean(owners,[batch,queries,1],&device);
                let dims=draws.values.dims();
                draws.values=draws.values.mask_where(mask.clone().unsqueeze_dim::<4>(3).expand(dims),event_draws.values);
                draws.valid=draws.valid.mask_where(mask.clone(),event_draws.valid);
                draws.supplied_span_indices=match (draws.supplied_span_indices,event_draws.supplied_span_indices) {
                    (Some(positive),Some(event))=>Some(positive.mask_where(mask.unsqueeze_dim::<4>(3).expand(event.dims()),event)),
                    (positive,_)=>positive,
                };
                Some((gold,bytes,selected))
            }
            _=>None,
        };
        let mut sample=own.sampling_source.sample_joint_bytes(&draws,own.byte_projection(),&own.context,&uniforms.bytes,
            own.byte_log_evidence.as_ref(),own.no_relation);
        if let Some((gold,bytes,selected))=evented {
            let (bytes,valid)=own.conditional_byte_union(&gold,&bytes,selected,sample.bytes,uniforms.byte_unions)?;
            sample.bytes=bytes;sample.valid=sample.valid.bool_and(valid.reshape([batch,queries,1]));
        }
        // Slots at or above the count are EMPTY whatever their positive draw was.
        let above=(0..batch*queries).map(|owner|reference.owner_document(owner)
            .is_none_or(|(row,document)|logical_ids[owner]>=choices[row][document].1)).collect::<Vec<_>>();
        let above=boolean(above,[batch,queries,1,1],&sample.valid.device());
        let relation=sample.tokens.clone().slice([0..batch,0..queries,0..1,0..1]).mask_fill(above.clone(),own.no_relation as i64);
        sample.tokens=sample.tokens.slice_assign([0..batch,0..queries,0..1,0..1],relation);
        sample.valid=sample.valid.bool_or(above.reshape([batch,queries,1]));
        own.clean_assignments(sample,reference)
    }

    /// Readout view of this step under the count node (design §23, D8): candidate scores,
    /// EMPTY probabilities, relation marginals and proposal roots all use P(z, C | s).
    /// `posteriors[row][document]` is each document's unconstrained count-node law.
    pub fn count_view(&self,posteriors:&[Vec<CountPosterior>],reference:&FieldReference,logical_ids:&[usize])->Result<TripletStep,String> {
        let own=self.read_only_own();let prepared=own.prepared();
        let [batch,queries,_]=self.hidden.dims();let roots=prepared.root_states();
        let documents=self.context.document_ranges.iter().map(|row|row.len()).max().unwrap_or(0).max(1);
        if posteriors.len()!=batch||posteriors.iter().zip(self.context.document_ranges.iter()).any(|(row,ranges)|row.len()!=ranges.len())
            ||posteriors.iter().flatten().any(|posterior|posterior.log_probability.len()!=roots) {
            return Err("count view needs one root-count law per document".into());
        }
        // Both slot tails are accumulated in the log domain: a finite EMPTY log mass stays finite
        // however close P(z, C > i) is to P(z), and -∞ is a structurally impossible EMPTY.
        let mut positive=vec![f32::NEG_INFINITY;batch*queries*roots];let mut empty=positive.clone();
        let mut document_roots=vec![f32::NEG_INFINITY;batch*documents*roots];
        let tails=posteriors.iter().map(|row|row.iter().map(|posterior|{
            let slots=posterior.log_probability[0].len();
            (posterior.log_positive_roots(slots),posterior.log_empty_roots(slots),posterior.log_roots())
        }).collect::<Vec<_>>()).collect::<Vec<_>>();
        for (row,list) in tails.iter().enumerate() {for (document,(_,_,marginal)) in list.iter().enumerate() {
            for z in 0..roots {document_roots[(row*documents+document)*roots+z]=marginal[z] as f32;}
        }}
        for owner in 0..batch*queries {
            let Some((row,document))=reference.owner_document(owner) else {continue;};
            let (above,below,_)=&tails[row][document];let slot=logical_ids[owner];
            if slot>=above.len() {return Err("count view slot exceeds the count support".into());}
            for z in 0..roots {positive[owner*roots+z]=above[slot][z] as f32;empty[owner*roots+z]=below[slot][z] as f32;}
        }
        let device=self.hidden.device();
        let tensor=|values:Vec<f32>,shape:[usize;3]|Tensor::<3>::from_data(TensorData::new(values,shape),&device).inner();
        let view=prepared.with_count(tensor(positive,[batch,queries,roots]),tensor(empty,[batch,queries,roots]),
            tensor(document_roots,[batch,documents,roots]));
        let mut step=self.clone();let view=Arc::new(view);
        step.prepared=OnceLock::from(view.clone());step.decisions=OnceLock::from(view);
        Ok(step)
    }

    /// The count node's slot factor of each raw event group, `[groups,Z]` in group order: the
    /// positive event mass given root z divided by the owner's evidence-free positive mass, so a
    /// materialised slot carries its evidence and an unmaterialised one its bare positive leaf
    /// probability (design §23). Attached when this step is.
    pub fn count_raw_event_factors(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<2> {
        let canonical=dre_core::profile::component("count_factors_canonical_events",||self.hidden.device());
        let (gold,bytes)=self.canonical_raw_events(gold,byte_alternatives).expect("valid canonical count event metadata");
        drop(canonical);
        self.count_canonical_event_factors(&gold,&bytes,crate::joint_circuit::EVENT_TILE_ROWS)
    }
    /// `count_raw_event_factors` of complete events that already list every legal token/byte alias
    /// of their raw spans, group by group in token order with sorted byte alternatives (the alias
    /// closure is the identity on them, so it is not recomputed), contracted in tiles of at most
    /// `row_limit` alternative rows; the values do not depend on the tile.
    pub fn count_canonical_event_factors(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>],row_limit:usize)->Tensor<2> {
        let phase=|name:&'static str|dre_core::profile::component(name,||self.hidden.device());
        let raw=phase("count_factors_raw_log_factors");
        let factors=self.raw_log_factors(gold,byte_alternatives);
        drop(raw);
        let _contraction=phase("count_factors_contraction");
        self.prepared().count_event_factors(gold,&factors,row_limit)
    }
}
