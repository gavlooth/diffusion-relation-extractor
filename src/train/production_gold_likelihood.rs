//! D9 read-only queries on the actual post-birth circuit. One-to-one placement is
//! training's detached matcher. The scored event is the disjoint union of the
//! fact's exact raw-boundary aliases at one real slot, never a law over final lists.
use super::*;
use dre_relations::chain_circuit::ChainCall;
use dre_relations::field_state::{FieldReference,MaskedState};
use dre_relations::pointer::SourcePointerContext;
use dre_relations::triplet_head::TripletStep;
use dre_relations::SlotPlan;

#[derive(Debug,Clone,Serialize)]
pub(crate) struct TargetScore {
    pub slot:usize,
    /// Zero probability serializes as null with `zero_mass=true`; an unborn
    /// slot has no TargetScore at all.
    pub log_p:f64,
    pub zero_mass:bool,
}
#[derive(Debug,Clone,Serialize)]
pub(crate) struct GoldTarget {
    pub entity_triple:[usize;3],
    pub fixed:Option<TargetScore>,
    pub rematched:Option<TargetScore>,
    pub decoding_fixed:Option<TargetScore>,
    pub fixed_slot_empty_probability:Option<f64>,
    pub fixed_slot_empty_log_p:Option<f64>,
    /// Fixed held-out relation; reveal only previously unsupplied endpoints,
    /// using the same first-frame token+byte alias at both roles.
    pub relation_reveal:Option<[Reveal;5]>,
    pub input_soft_relation_argmax:Option<usize>,
}
#[derive(Debug,Clone,Copy,Default,Serialize)]
pub(crate) struct Reveal {
    pub gold_probability:f64,
    pub normalized_mass:f64,
    pub gold_is_unique_maximum:bool,
}
#[derive(Debug,Clone,Default,Serialize)]
pub(crate) struct GoldCall {
    pub call:usize,
    pub slots:usize,
    pub revealed_fields:usize,
    pub decoding_temperature:f32,
    pub targets:Vec<GoldTarget>,
    pub fixed_assigned:usize,
    pub fixed_log_p_sum:f64,
    pub rematched_assigned:usize,
    pub rematched_log_p_sum:f64,
    pub rematched_moved_targets:usize,
}
#[derive(Debug,Clone,Default,Serialize)]
pub(crate) struct DocumentGoldLikelihood {
    pub labelled_facts:usize,
    pub exhaustive:bool,
    pub elapsed_ms:f64,
    pub calls:Vec<GoldCall>,
    /// Gold facts placed at the growth-free call (`Extraction::settled_readout`), scored there
    /// and at the terminal call; empty without that call.
    pub settled_calls:Vec<GoldCall>,
}
pub(crate) struct GoldLikelihoodRun {
    gold:Vec<GoldTriplet>,
    identities:Vec<[usize;3]>,
    fixed:Option<Vec<Option<(usize,usize)>>>,
    result:DocumentGoldLikelihood,
}

fn scalar(tensor:Tensor<1>)->Result<f64,String>{
    Ok(f64::from(tensor.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?[0]))
}
fn score_at(step:&TripletStep,circuit:&ChainCall,condition:&[ChainEvidence],log_condition:f64,fact:&GoldTriplet,slot:usize)
    ->Result<TargetScore,String>{
    let mut sum=f64::NEG_INFINITY;
    for alias in &fact.alternatives {
        let joint=scalar(step.canonical_assignment_log_evidence(circuit,condition,0,slot,GoldTriplet::assignment(alias))?)?;
        if joint==f64::NEG_INFINITY {continue;}
        if !joint.is_finite(){return Err("invalid canonical assignment log mass".into());}
        let high=sum.max(joint);
        sum=high+(sum.min(joint)-high).exp().ln_1p();
    }
    let log_p=sum-log_condition;
    Ok(TargetScore{slot,log_p,zero_mass:log_p==f64::NEG_INFINITY})
}

fn reveal_curve(circuit:&ChainCall,condition:&ChainEvidence,slot:usize,fact:&GoldTriplet,alias:usize)->Result<[Reveal;5],String>{
    let endpoints=GoldTriplet::assignment(&fact.alternatives[alias]).endpoints;
    let mut evidence=condition.clone();
    let mut curve=[Reveal::default();5];
    for (k,point) in curve.iter_mut().enumerate() {
        if k>0 && matches!(condition.fields[slot][k],FieldEvidence::Hidden) {
            evidence.fields[slot][k]=FieldEvidence::EndpointValues(vec![endpoints[k-1]]);
        }
        let marginals=circuit.marginals(std::slice::from_ref(&evidence));
        let labels=marginals.relation.dims()[2];
        let values=marginals.relation.slice([0..1,slot..slot+1,0..labels]).into_data()
            .convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
        // H070's relation marginal includes local EMPTY in the ordinary label axis.
        point.normalized_mass=values.iter().map(|&p|f64::from(p)).sum::<f64>();
        point.gold_probability=f64::from(values[fact.label]);
        point.gold_is_unique_maximum=values.iter().enumerate().all(|(i,p)|i==fact.label||*p<values[fact.label]);
        if !point.normalized_mass.is_finite() || !point.gold_probability.is_finite() {return Err("nonfinite fixed-hidden-target reveal query".into());}
    }
    Ok(curve)
}

impl GoldLikelihoodRun {
    pub(crate) fn new(config:&RelationExtractorConfig,example:&ProductionExample,plan:&SlotPlan,
        context:&SourcePointerContext,_reference:&FieldReference)->Result<Self,String>{
        if plan.batch()!=1 || plan.documents_in_row(0)!=1 {return Err("gold likelihood measures one document".into());}
        let doc=Document{example:0,row:0,document:0,first_token:0};
        let identities=gold_identities(example,config)?;
        let gold=gold_triplets(example,config,context,&doc)?;
        let result=DocumentGoldLikelihood{labelled_facts:gold.len(),exhaustive:example.trusted_facts.is_some(),..Default::default()};
        Ok(Self{gold,identities,fixed:None,result})
    }
    pub(crate) fn measure(&mut self,call:usize,step:&TripletStep,state:&MaskedState,supplied_mentions:Option<&[[PointerEndpoint;2]]>)->Result<(),String>{
        let slot_owners=match step.call.documents(){
            [document] if document.slots.len()==state.owners()=>document.slots.as_slice(),
            _=>return Err("D9 circuit owners differ from the materialized document".into()),
        };
        let slots=slot_owners.len();
        // Hold out predicted hard observations for this read-only probe. The
        // actual state already conditions the frame; supplied restrictions stay.
        let condition=supplied_condition(step,state)?;
        if condition.supplied_endpoint_mentions.as_deref()!=supplied_mentions {
            return Err("D9 supplied mention inventory differs from the extraction law".into());
        }
        let evidence=[condition];
        let matched=matched_aliases(step,&evidence[0],&self.gold,&[])?;
        let mut positions=vec![None;self.gold.len()];
        for (slot,target) in matched.into_iter().enumerate(){if let Some((fact,alias))=target {positions[fact]=Some((slot,alias));}}
        let fixed=self.fixed.get_or_insert_with(||positions.clone());
        let mut row=GoldCall{call,slots,decoding_temperature:step.call.temperature(),revealed_fields:state.revealed_indices()
            .iter().chain(state.supplied_indices()).flatten().filter(|x|x.is_some()).count(),..Default::default()};
        let unit=step.call.untempered();
        let mut denominators=[0.;2];
        let mut empties=Vec::new();
        if slots>0 && !self.gold.is_empty() {
            denominators=[scalar(unit.log_evidence(&evidence))?,scalar(step.call.log_evidence(&evidence))?];
            if denominators.iter().any(|x|!x.is_finite()){return Err("zero or invalid diagnostic conditioning probability".into());}
            empties=unit.marginals(&evidence).empty.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
        }
        let soft=state.soft_mask().filter(|mask|!mask.input_closed&&mask.present.iter().any(|p|*p));
        let soft_rows=soft.filter(|_|fixed.iter().any(Option::is_some)).map(|mask|mask.relation.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())).transpose()?;
        for (index,fact) in self.gold.iter().enumerate(){
            let fixed_slot=fixed[index].map(|(slot,_)|slot);
            let rematched_slot=positions[index].map(|(slot,_)|slot);
            let reveal=fixed[index].filter(|(slot,_)|matches!(evidence[0].fields[*slot][0],FieldEvidence::Hidden));
            let input_soft_relation_argmax=reveal.and_then(|(slot,_)|{
                let mask=soft?;let owner=slot_owners[slot];
                if !mask.present[owner] || state.revealed_indices()[owner][0].is_some(){return None;}
                let width=mask.relation.dims()[2];let values=&soft_rows.as_ref()?[owner*width..(owner+1)*width];
                let (best,&max)=values.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1))?;
                values.iter().enumerate().all(|(i,p)|i==best||*p<max).then_some(best)
            });
            let score=|slot:usize|score_at(step,&unit,&evidence,denominators[0],fact,slot);
            let fixed=fixed_slot.map(score).transpose()?;
            let rematched=if rematched_slot==fixed_slot{fixed.clone()}else{rematched_slot.map(score).transpose()?};
            let decoding_fixed=fixed_slot.map(|slot|score_at(step,&step.call,&evidence,denominators[1],fact,slot)).transpose()?;
            if let Some(target)=&fixed {row.fixed_assigned+=1;row.fixed_log_p_sum+=target.log_p;}
            if let Some(target)=&rematched {row.rematched_assigned+=1;row.rematched_log_p_sum+=target.log_p;}
            if fixed_slot.zip(rematched_slot).is_some_and(|(a,b)|a!=b){row.rematched_moved_targets+=1;}
            let empty=fixed_slot.map(|slot|f64::from(empties[slot]));
            row.targets.push(GoldTarget{entity_triple:self.identities[index],fixed,rematched,decoding_fixed,
                fixed_slot_empty_probability:empty,fixed_slot_empty_log_p:empty.map(f64::ln),
                input_soft_relation_argmax,relation_reveal:reveal.map(|(slot,alias)|reveal_curve(&unit,&evidence[0],slot,fact,alias)).transpose()?});
        }
        self.result.calls.push(row);
        Ok(())
    }
    pub(crate) fn finish(self)->DocumentGoldLikelihood{self.result}
}
