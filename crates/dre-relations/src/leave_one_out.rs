//! Exact leave-one-out conditionals of revealed fields (docs/soft_masked_diffusion_design.md
//! §B4 step 4; S2 App. D.1 Eq.(15)): log P(v_f | E∖f) = log P(E) − log P(E∖f), with E the
//! revealed and supplied fields, both terms one count-node mass over the call's circuit.
use super::*;
use crate::count_node::{CountEvent,limit_evidence};
use crate::joint_circuit::EVENT_TILE_ROWS;

impl TripletStep {
    /// log P(v_f | every other revealed and supplied field, soft masks) under this call's
    /// circuit and count node, for every predicted reveal of `state`; `None` for hidden and
    /// supplied fields and padding. Call it on the plain step of `state` (not a count view);
    /// `kappa[row][document]` is the count network's log κ_z(C), `[Z][Q+1]`.
    pub fn leave_one_out_log_probabilities(&self,state:&MaskedState,reference:&FieldReference,logical_ids:&[usize],
        kappa:&[Vec<Vec<Vec<f64>>>])->Result<Vec<[Option<f64>;5]>,String> {
        let owners=state.owners();let no_relation=state.no_relation;
        let mut result=vec![[None;5];owners];
        if logical_ids.len()!=owners {return Err("leave-one-out needs one logical ID per owner".into());}
        if state.revealed_indices().iter().all(|fields|fields.iter().all(Option::is_none)) {return Ok(result);}
        let base=self.without_hard_evidence(reference)?;
        let documents=base.count_slots(reference,logical_ids)?;
        if kappa.len()!=documents.len()||kappa.iter().zip(&documents).any(|(kappa,documents)|kappa.len()!=documents.len()) {
            return Err("leave-one-out needs one count law per document".into());
        }
        // One positive event per row slot with a positive conditioning and per held-out field.
        let predicted=|owner:usize|(0..5).filter(move |&field|state.revealed_indices()[owner][field].is_some());
        let mut events=Vec::new();let mut groups=std::collections::BTreeMap::new();
        for document in documents.iter().flatten() {for &owner in &document.owners {
            for without in std::iter::once(None).chain(predicted(owner).map(Some)) {
                let values=state.owner_conditioning(owner,without);
                if values[0]!=Some(no_relation)&&values.iter().any(Option::is_some) {groups.insert((owner,without),events.len());events.push((owner,values));}
            }
        }}
        let roots=base.prepared().root_states();
        let factors=if events.is_empty() {Vec::new()} else {
            let (gold,bytes)=base.canonical_events(&events,reference)?;
            host("leave_one_out_factors",base.count_canonical_event_factors(&gold,&bytes,EVENT_TILE_ROWS))?
        };
        for (row,list) in documents.iter().enumerate() {for (document,slots) in list.iter().enumerate() {
            let kappa=&kappa[row][document];
            let capacity=kappa.first().ok_or("count law has no roots")?.len()-1;
            let members=(0..owners).filter(|&owner|reference.owner_document(owner)==Some((row,document))).collect::<Vec<_>>();
            // log P(E with `held` hidden): slot masses from the conditioning, count limits from every member.
            let mass=|held:Option<(usize,usize)>|->Result<f64,String> {
                let without=|owner:usize|held.filter(|&(held,_)|held==owner).map(|(_,field)|field);
                let (mut positive,mut empty)=(slots.positive.clone(),slots.empty.clone());
                for (index,&owner) in slots.owners.iter().enumerate() {
                    let values=state.owner_conditioning(owner,without(owner));
                    if values[0]==Some(no_relation) {positive[index].fill(f64::NEG_INFINITY);}
                    else if values.iter().any(Option::is_some) {
                        let group=groups[&(owner,without(owner))];
                        positive[index]=factors[group*roots..(group+1)*roots].iter().map(|&value|f64::from(value)).collect();
                        empty[index].fill(f64::NEG_INFINITY);
                    }
                }
                let (mut lower,mut upper)=(0,None::<usize>);
                for &owner in &members {
                    let values=state.owner_conditioning(owner,without(owner));let slot=logical_ids[owner];
                    if values[0]==Some(no_relation) {upper=Some(upper.map_or(slot,|upper|upper.min(slot)));}
                    else if values.iter().any(Option::is_some) {lower=lower.max(slot+1);}
                }
                let inputs=crate::count_node::CountInputs {positive,empty,..slots.inputs(kappa.clone(),limit_evidence(capacity,lower,upper))?};
                Ok(inputs.posterior(&CountEvent::unconstrained(capacity)).log_mass)
            };
            let all=mass(None)?;
            if !all.is_finite() {return Err("revealed fields have zero probability under the call's circuit".into());}
            for &owner in &members {for field in predicted(owner) {result[owner][field]=Some(all-mass(Some((owner,field)))?);}}
        }}
        Ok(result)
    }

    /// The same call's circuit with no hard evidence: unweighted leaves plus the neutral byte
    /// integration every hidden field gets and the WP6 unary of the call. Detached.
    fn without_hard_evidence(&self,reference:&FieldReference)->Result<TripletStep,String> {
        let own=self.read_only_own();
        let circuit=own.unweighted.clone().ok_or("leave-one-out needs the step of a masked state")?;
        let [batch,queries,_]=own.hidden.dims();let owners=batch*queries;let width=own.context.none+1;
        let labels=own.relations.dims()[0];let device=own.hidden.device();
        let evidence=own.sampling_source.canonical_byte_evidence(Tensor::zeros([owners,4,reference.maximum_support()],&device));
        let projection=own.byte_projection();
        let effective=gpu_byte_evidence::integrate(projection.query.clone(),projection.source.clone(),
            evidence.log_weights.clone().permute([1,0,2]),evidence.source_aliases.clone(),evidence.owner_ranges.clone(),
            own.context.byte_outside.clone().float(),own.context.outside.clone().float().reshape([owners,width]));
        let mut weights:[Option<Tensor<3>>;5]=std::array::from_fn(|field|Some(if field==0 {Tensor::zeros([batch,queries,labels],&device)}
            else {effective.clone().slice([field-1..field,0..owners,0..width]).reshape([batch,queries,width])}));
        if let Some(unary)=&own.unary {
            for (weight,unary) in weights.iter_mut().zip(unary) {*weight=weight.take().map(|weight|weight+unary.clone());}
        }
        let mut base=own.clone();
        base.circuit=circuit.weighted(&weights,own.no_relation);
        if let Some(spans)=&own.supplied_spans {base.circuit=base.circuit.with_supplied_spans(Some(spans.clone()));}
        base.byte_log_evidence=Some(evidence);base.conditioning=None;base.unweighted=None;base.unary=None;
        Ok(base)
    }
}

fn host(name:&'static str,value:Tensor<2>)->Result<Vec<f32>,String> {
    dre_core::profile::host_readback(name,||value.inner().to_data().try_to_vec_as::<f32>()).map_err(|error|format!("{name}: {error:?}"))
}
