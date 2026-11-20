//! Exact conditional scores of single fields given the revealed ones (docs/soft_masked_diffusion_design.md
//! §B4 step 4; S2 App. D.1 Eq.(14)–(15)): with ℓ(S) the log mass of the evidence S under the call's
//! circuit and count node, a revealed field scores ℓ(E) − ℓ(E∖f) and a proposal ℓ(E ∪ {f}) − ℓ(E).
use super::*;
use std::collections::BTreeMap;
use crate::count_node::{CountEvent,CountInputs,limit_evidence};
use crate::joint_circuit::EVENT_TILE_ROWS;

/// One field changed in one owner's conditioning: `None` hides it, `Some(v)` sets it.
type Change=(usize,usize,Option<usize>);

impl TripletStep {
    /// log P(v_f | every other revealed and supplied field, soft masks) under this call's
    /// circuit and count node, for every predicted reveal of `state`; `None` for hidden and
    /// supplied fields and padding. Call it on the plain step of `state` (not a count view);
    /// `kappa[row][document]` is the count network's log κ_z(C), `[Z][Q+1]`.
    pub fn leave_one_out_log_probabilities(&self,state:&MaskedState,reference:&FieldReference,logical_ids:&[usize],
        kappa:&[Vec<Vec<Vec<f64>>>])->Result<Vec<[Option<f64>;5]>,String> {
        let changes=(0..state.owners()).flat_map(|owner|(0..5).filter(move |&field|state.revealed_indices()[owner][field].is_some())
            .map(move |field|(owner,field,None))).collect::<Vec<_>>();
        let (all,changed)=self.evidence_masses(state,reference,logical_ids,kappa,&changes)?;
        let mut result=vec![[None;5];state.owners()];
        for (&(owner,field,_),mass) in changes.iter().zip(changed) {result[owner][field]=Some(all[&reference.owner_document(owner).unwrap()]-mass);}
        Ok(result)
    }

    /// log P(X̂_f | revealed and supplied fields, soft masks) of every proposed value of a hidden
    /// field (`proposals[owner][field]`, canonical; ⊥ means EMPTY), under the same circuit and count
    /// node as `leave_one_out_log_probabilities`; `None` where nothing is proposed or the field
    /// is not hidden.
    pub fn proposal_log_probabilities(&self,state:&MaskedState,reference:&FieldReference,logical_ids:&[usize],
        kappa:&[Vec<Vec<Vec<f64>>>],proposals:&[[Option<usize>;5]])->Result<Vec<[Option<f64>;5]>,String> {
        if proposals.len()!=state.owners() {return Err("proposals need one row per owner".into());}
        let hidden=|owner:usize,field:usize|state.revealed_indices()[owner][field].is_none()&&state.supplied_indices()[owner][field].is_none();
        let changes=(0..state.owners()).flat_map(|owner|(0..5).filter_map(move |field|
            proposals[owner][field].filter(|_|hidden(owner,field)).map(|value|(owner,field,Some(value))))).collect::<Vec<_>>();
        let (all,changed)=self.evidence_masses(state,reference,logical_ids,kappa,&changes)?;
        let mut result=vec![[None;5];state.owners()];
        for (&(owner,field,_),mass) in changes.iter().zip(changed) {result[owner][field]=Some(mass-all[&reference.owner_document(owner).ok_or("a proposal addresses padding")?]);}
        Ok(result)
    }

    /// ℓ(E) per document and ℓ of E with each change applied, from one detached circuit without
    /// hard evidence: per-root slot factors of canonical partial events (`count_event_factors`)
    /// and the count node's mass with the revealed count limits.
    fn evidence_masses(&self,state:&MaskedState,reference:&FieldReference,logical_ids:&[usize],kappa:&[Vec<Vec<Vec<f64>>>],
        changes:&[Change])->Result<(BTreeMap<(usize,usize),f64>,Vec<f64>),String> {
        let owners=state.owners();let no_relation=state.no_relation;
        if logical_ids.len()!=owners {return Err("conditional scores need one logical ID per owner".into());}
        if changes.is_empty() {return Ok((BTreeMap::new(),Vec::new()));}
        let phase=|name:&'static str|dre_core::profile::component(name,||self.hidden.device());
        let base_phase=phase("conditional_base");
        let base=self.without_hard_evidence(reference)?;
        let documents=base.count_slots(reference,logical_ids)?;
        drop(base_phase);
        if kappa.len()!=documents.len()||kappa.iter().zip(&documents).any(|(kappa,documents)|kappa.len()!=documents.len()) {
            return Err("conditional scores need one count law per document".into());
        }
        let condition=|owner:usize,change:Option<&Change>|state.owner_conditioning(owner,
            change.filter(|change|change.0==owner).map(|&(_,field,value)|(field,value)));
        let possible=|&(owner,field,value):&Change|state.possible(owner,Some((field,value)));
        let positive=|values:&[Option<usize>;5]|values[0]!=Some(no_relation)&&values.iter().any(Option::is_some);
        // One partial event per positive conditioning that any evaluated evidence needs.
        let mut groups=BTreeMap::<(usize,[Option<usize>;5]),usize>::new();
        for owner in (0..owners).filter(|&owner|reference.owner_document(owner).is_some()) {
            for change in std::iter::once(None).chain(changes.iter().filter(|change|change.0==owner&&possible(change)).map(Some)) {
                let values=condition(owner,change);
                if positive(&values) {let next=groups.len();groups.entry((owner,values)).or_insert(next);}
            }
        }
        let factors_phase=phase("conditional_factors");
        let roots=base.prepared().root_states();
        let factors=if groups.is_empty() {Vec::new()} else {
            let mut events=vec![(0,[None;5]);groups.len()];
            for (&(owner,values),&group) in &groups {events[group]=(owner,values);}
            let (gold,bytes)=base.canonical_events(&events,reference)?;
            host("conditional_score_factors",base.count_canonical_event_factors(&gold,&bytes,EVENT_TILE_ROWS))?
        };
        let members=|row:usize,document:usize|(0..owners).filter(move |&owner|reference.owner_document(owner)==Some((row,document)));
        let mass=|row:usize,document:usize,change:Option<&Change>|->Result<f64,String> {
            let slots=&documents[row][document];let kappa=&kappa[row][document];
            let capacity=kappa.first().ok_or("count law has no roots")?.len()-1;
            let (mut positive_mass,mut empty_mass)=(slots.positive.clone(),slots.empty.clone());
            let (mut lower,mut upper)=(0,None::<usize>);
            for owner in members(row,document) {
                let values=condition(owner,change);let slot=logical_ids[owner];
                if values[0]==Some(no_relation) {
                    upper=Some(upper.map_or(slot,|upper|upper.min(slot)));
                    if slot<positive_mass.len() {positive_mass[slot].fill(f64::NEG_INFINITY);}
                } else if positive(&values) {
                    lower=lower.max(slot+1);
                    if slot>=capacity {return Err("a revealed positive slot exceeds the count capacity".into());}
                    // Slots between the rows and this one carry no evidence: a bare leaf when positive, one when EMPTY.
                    while positive_mass.len()<=slot {positive_mass.push(vec![slots.unmaterialised;roots]);empty_mass.push(vec![0.0;roots]);}
                    let group=groups[&(owner,values)];
                    positive_mass[slot]=factors[group*roots..(group+1)*roots].iter().map(|&value|f64::from(value)).collect();
                    empty_mass[slot].fill(f64::NEG_INFINITY);
                }
            }
            let inputs=CountInputs {root:slots.root.clone(),kappa:kappa.clone(),count_evidence:limit_evidence(capacity,lower,upper),
                positive:positive_mass,empty:empty_mass,unmaterialised:slots.unmaterialised};
            inputs.validate()?;
            Ok(inputs.posterior(&CountEvent::unconstrained(capacity)).log_mass)
        };
        drop(factors_phase);
        let _masses=phase("conditional_masses");
        let mut all=BTreeMap::new();
        for (row,list) in documents.iter().enumerate() {for document in 0..list.len() {
            let value=mass(row,document,None)?;
            if !value.is_finite() {return Err("revealed fields have zero probability under the call's circuit".into());}
            all.insert((row,document),value);
        }}
        let changed=changes.iter().map(|change|{
            let (row,document)=reference.owner_document(change.0).ok_or("a change addresses padding")?;
            if possible(change) {mass(row,document,Some(change))} else {Ok(f64::NEG_INFINITY)}
        }).collect::<Result<Vec<_>,String>>()?;
        Ok((all,changed))
    }

    /// The same call's circuit with no hard evidence: unweighted leaves plus the neutral byte
    /// integration every hidden field gets and the WP6 unary of the call. Detached.
    fn without_hard_evidence(&self,reference:&FieldReference)->Result<TripletStep,String> {
        let own=self.read_only_own();
        let circuit=own.unweighted.clone().ok_or("conditional scores need the step of a masked state")?;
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
