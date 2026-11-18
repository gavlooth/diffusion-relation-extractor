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
}
impl CountSlots {
    /// Count-node inputs with this document's count law and count evidence.
    pub fn inputs(&self,kappa:Vec<Vec<f64>>,count_evidence:Vec<f64>)->Result<CountInputs,String> {
        let inputs=CountInputs {root:self.root.clone(),kappa,count_evidence,positive:self.positive.clone(),empty:self.empty.clone()};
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
        let mut result=(0..batch).map(|row|(0..self.context.document_ranges[row].len()).map(|document|CountSlots {
            root:prior[(row*documents+document)*roots..(row*documents+document+1)*roots].iter().map(|&v|f64::from(v)).collect(),
            positive:Vec::new(),empty:Vec::new(),owners:Vec::new()}).collect::<Vec<_>>()).collect::<Vec<_>>();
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
        let uniforms=own.clean_uniforms(reference,keys,logical_ids,seed,purpose,None)?;
        let draws=own.prepared().sample_positive_given_roots(&roots,&uniforms.slots,own.no_relation);
        let mut sample=own.sampling_source.sample_joint_bytes(&draws,own.byte_projection(),&own.context,&uniforms.bytes,
            own.byte_log_evidence.as_ref(),own.no_relation);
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
            ||posteriors.iter().flatten().any(|posterior|posterior.probability.len()!=roots) {
            return Err("count view needs one root-count law per document".into());
        }
        let log=|p:f64|if p>0.0 {p.ln() as f32} else {f32::NEG_INFINITY};
        let mut positive=vec![f32::NEG_INFINITY;batch*queries*roots];let mut empty=positive.clone();
        let mut document_roots=vec![f32::NEG_INFINITY;batch*documents*roots];
        let tails=posteriors.iter().map(|row|row.iter().map(|posterior|{
            let slots=posterior.probability[0].len();(posterior.positive_roots(slots),posterior.roots())
        }).collect::<Vec<_>>()).collect::<Vec<_>>();
        for (row,list) in tails.iter().enumerate() {for (document,(_,marginal)) in list.iter().enumerate() {
            for z in 0..roots {document_roots[(row*documents+document)*roots+z]=log(marginal[z]);}
        }}
        for owner in 0..batch*queries {
            let Some((row,document))=reference.owner_document(owner) else {continue;};
            let (tail,marginal)=&tails[row][document];let slot=logical_ids[owner];
            if slot>=tail.len() {return Err("count view slot exceeds the count support".into());}
            for z in 0..roots {
                positive[owner*roots+z]=log(tail[slot][z]);empty[owner*roots+z]=log((marginal[z]-tail[slot][z]).max(0.0));
            }
        }
        let device=self.hidden.device();
        let tensor=|values:Vec<f32>,shape:[usize;3]|Tensor::<3>::from_data(TensorData::new(values,shape),&device).inner();
        let view=prepared.with_count(tensor(positive,[batch,queries,roots]),tensor(empty,[batch,queries,roots]),
            tensor(document_roots,[batch,documents,roots]));
        let mut step=own.clone();let view=Arc::new(view);
        step.prepared=OnceLock::from(view.clone());step.decisions=OnceLock::from(view);
        Ok(step)
    }
}
