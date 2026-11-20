//! Exact conditional scores of single fields given the revealed ones (docs/soft_masked_diffusion_design.md
//! §B4 step 4; S2 App. D.1 Eq.(14)–(15)): with ℓ(S) the log mass of the evidence S under the call's
//! circuit and count node, a revealed field scores ℓ(E) − ℓ(E∖f) and a proposal ℓ(E ∪ {f}) − ℓ(E).
use super::*;
use std::collections::BTreeMap;
use crate::count_node::{CountEvent,CountInputs,limit_evidence};
use crate::joint_circuit::EVENT_TILE_ROWS;

/// One field changed in one owner's conditioning: `None` hides a revealed field (its
/// leave-one-out score), `Some(v)` sets a hidden one (its proposal score).
pub type Change=(usize,usize,Option<usize>);

/// Exact conditional scores under one call's circuit and count node. The circuit without hard
/// evidence and its count-slot inputs do not depend on which fields are revealed, so they are
/// built once per call and serve every masked state of the call's slot set; the slot factor of
/// each (owner, conditioning) partial event is contracted once and kept.
pub struct ConditionalScores<'a> {
    base:TripletStep,documents:Vec<Vec<CountSlots>>,roots:usize,
    reference:&'a FieldReference,logical_ids:&'a [usize],kappa:&'a [Vec<Vec<Vec<f64>>>],
    factors:BTreeMap<(usize,[Option<usize>;5]),Vec<f64>>,
}

impl TripletStep {
    /// The conditional scores of this call's circuit and count node. Call it on the plain step of
    /// a masked state (not a count view); `kappa[row][document]` is the count network's log κ_z(C),
    /// `[Z][Q+1]`.
    pub fn conditional_scores<'a>(&self,reference:&'a FieldReference,logical_ids:&'a [usize],kappa:&'a [Vec<Vec<Vec<f64>>>])
        ->Result<ConditionalScores<'a>,String> {
        let [batch,queries,_]=self.hidden.dims();
        if logical_ids.len()!=batch*queries {return Err("conditional scores need one logical ID per owner".into());}
        let _phase=dre_core::profile::component("conditional_base",||self.hidden.device());
        let base=self.without_hard_evidence(reference)?;
        let documents=base.count_slots(reference,logical_ids)?;
        if kappa.len()!=documents.len()||kappa.iter().zip(&documents).any(|(kappa,documents)|kappa.len()!=documents.len()) {
            return Err("conditional scores need one count law per document".into());
        }
        let roots=base.prepared().root_states();
        Ok(ConditionalScores{base,documents,roots,reference,logical_ids,kappa,factors:BTreeMap::new()})
    }

    /// The same call's circuit with no hard evidence: unweighted leaves plus the neutral byte
    /// integration every hidden field gets and the call's soft-evidence unary. Detached.
    pub(super) fn without_hard_evidence(&self,reference:&FieldReference)->Result<TripletStep,String> {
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

impl ConditionalScores<'_> {
    /// log P(v_f | every other revealed and supplied field, soft masks) for every predicted reveal
    /// of `state`; `None` for hidden and supplied fields and padding.
    pub fn leave_one_out(&mut self,state:&MaskedState)->Result<Vec<[Option<f64>;5]>,String> {
        let changes=(0..state.owners()).flat_map(|owner|(0..5).filter(move |&field|state.revealed_indices()[owner][field].is_some())
            .map(move |field|(owner,field,None))).collect::<Vec<_>>();
        self.table(state,&changes)
    }

    /// log P(X̂_f | revealed and supplied fields, soft masks) of every proposed value of a hidden
    /// field (`proposals[owner][field]`, canonical; ⊥ means EMPTY); `None` where nothing is
    /// proposed or the field is not hidden.
    pub fn proposals(&mut self,state:&MaskedState,proposals:&[[Option<usize>;5]])->Result<Vec<[Option<f64>;5]>,String> {
        if proposals.len()!=state.owners() {return Err("proposals need one row per owner".into());}
        let hidden=|owner:usize,field:usize|state.revealed_indices()[owner][field].is_none()&&state.supplied_indices()[owner][field].is_none();
        let changes=(0..state.owners()).flat_map(|owner|(0..5).filter_map(move |field|
            proposals[owner][field].filter(|_|hidden(owner,field)).map(|value|(owner,field,Some(value))))).collect::<Vec<_>>();
        self.table(state,&changes)
    }

    /// `scores` of `changes` laid out per owner and field (a field is changed at most once).
    pub fn table(&mut self,state:&MaskedState,changes:&[Change])->Result<Vec<[Option<f64>;5]>,String> {
        let scores=self.scores(state,changes)?;
        let mut result=vec![[None;5];state.owners()];
        for (&(owner,field,_),score) in changes.iter().zip(scores) {result[owner][field]=Some(score);}
        Ok(result)
    }

    /// One score per change at `state`: ℓ(E) − ℓ(E∖f) when it hides a revealed field,
    /// ℓ(E ∪ {f = v}) − ℓ(E) when it sets a hidden one (−∞ when v is impossible).
    pub fn scores(&mut self,state:&MaskedState,changes:&[Change])->Result<Vec<f64>,String> {
        if changes.is_empty() {return Ok(Vec::new());}
        let (owners,no_relation,reference,logical_ids,roots)=(state.owners(),state.no_relation,self.reference,self.logical_ids,self.roots);
        if logical_ids.len()!=owners {return Err("conditional scores need one logical ID per owner".into());}
        let phase=|name:&'static str|dre_core::profile::component(name,||self.base.hidden.device());
        let condition=|owner:usize,change:Option<&Change>|state.owner_conditioning(owner,
            change.filter(|change|change.0==owner).map(|&(_,field,value)|(field,value)));
        let possible=|&(owner,field,value):&Change|state.possible(owner,Some((field,value)));
        let positive=|values:&[Option<usize>;5]|values[0]!=Some(no_relation)&&values.iter().any(Option::is_some);
        // One partial event per positive conditioning that any evaluated evidence needs and no
        // earlier query of this call contracted.
        let factors_phase=phase("conditional_factors");
        let mut events=Vec::new();
        for owner in (0..owners).filter(|&owner|reference.owner_document(owner).is_some()) {
            for change in std::iter::once(None).chain(changes.iter().filter(|change|change.0==owner&&possible(change)).map(Some)) {
                let values=condition(owner,change);
                if positive(&values)&&!self.factors.contains_key(&(owner,values))&&!events.contains(&(owner,values)) {events.push((owner,values));}
            }
        }
        if !events.is_empty() {
            let (gold,bytes)=self.base.canonical_events(&events,reference)?;
            let factors=host("conditional_score_factors",self.base.count_canonical_event_factors(&gold,&bytes,EVENT_TILE_ROWS))?;
            for (event,factors) in events.into_iter().zip(factors.chunks_exact(roots)) {
                self.factors.insert(event,factors.iter().map(|&value|f64::from(value)).collect());
            }
        }
        drop(factors_phase);
        let _masses=phase("conditional_masses");
        let (documents,kappa,factors)=(&self.documents,self.kappa,&self.factors);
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
                    positive_mass[slot].clone_from(&factors[&(owner,values)]);
                    empty_mass[slot].fill(f64::NEG_INFINITY);
                }
            }
            let inputs=CountInputs {root:slots.root.clone(),kappa:kappa.clone(),count_evidence:limit_evidence(capacity,lower,upper),
                positive:positive_mass,empty:empty_mass,unmaterialised:slots.unmaterialised};
            inputs.validate()?;
            Ok(inputs.posterior(&CountEvent::unconstrained(capacity)).log_mass)
        };
        let mut all=BTreeMap::new();
        for (row,list) in documents.iter().enumerate() {for document in 0..list.len() {
            let value=mass(row,document,None)?;
            if !value.is_finite() {return Err("revealed fields have zero probability under the call's circuit".into());}
            all.insert((row,document),value);
        }}
        changes.iter().map(|change|{
            let document=reference.owner_document(change.0).ok_or("a change addresses padding")?;
            let changed=if possible(change) {mass(document.0,document.1,Some(change))?} else {f64::NEG_INFINITY};
            Ok(match change.2 {None=>all[&document]-changed,Some(_)=>changed-all[&document]})
        }).collect()
    }
}

fn host(name:&'static str,value:Tensor<2>)->Result<Vec<f32>,String> {
    dre_core::profile::host_readback(name,||value.inner().to_data().try_to_vec_as::<f32>()).map_err(|error|format!("{name}: {error:?}"))
}
