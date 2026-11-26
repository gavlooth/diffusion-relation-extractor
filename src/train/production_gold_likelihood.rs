//! D9 read-only queries on the actual post-birth circuit. One-to-one placement is
//! training's detached matcher. The scored event is the disjoint union of the
//! fact's exact raw-boundary aliases at one real slot, never a law over final lists.
use super::*;
use dre_relations::chain_circuit::ChainCall;
use dre_relations::field_state::MaskedState;
use dre_relations::pointer::SourcePointerContext;
use dre_relations::triplet_head::TripletStep;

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
    /// Circuit queries this run made (H099 part B cost profile).
    pub queries:GoldQueries,
}
/// Circuit queries of a gold measurement: per call the conditioning (two log evidences and one
/// marginal), one canonical assignment log evidence per alias of every scored slot, and five
/// marginals per relation reveal curve.
#[derive(Debug,Clone,Copy,Default,Serialize)]
pub(crate) struct GoldQueries {pub calls:usize,pub conditioning:usize,pub score_evaluations:usize,pub reveal_queries:usize}

/// Element `index` of a per-document log mass.
fn scalar(tensor:Tensor<1>,index:usize)->Result<f64,String>{
    let values=tensor.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
    values.get(index).map(|&value|f64::from(value)).ok_or_else(||"log mass addresses no chain document".into())
}
/// `evidence`: one per chain document of the call; `document`: the one scored.
#[allow(clippy::too_many_arguments)]
fn score_at(step:&TripletStep,circuit:&ChainCall,evidence:&[ChainEvidence],document:usize,log_condition:f64,fact:&GoldTriplet,slot:usize)
    ->Result<TargetScore,String>{
    let mut sum=f64::NEG_INFINITY;
    for alias in &fact.alternatives {
        let joint=scalar(step.canonical_assignment_log_evidence(circuit,evidence,document,slot,GoldTriplet::assignment(alias))?,document)?;
        if joint==f64::NEG_INFINITY {continue;}
        if !joint.is_finite(){return Err("invalid canonical assignment log mass".into());}
        let high=sum.max(joint);
        sum=high+(sum.min(joint)-high).exp().ln_1p();
    }
    let log_p=sum-log_condition;
    Ok(TargetScore{slot,log_p,zero_mass:log_p==f64::NEG_INFINITY})
}

/// `owner`: the physical owner of chain position `slot` of `document`.
#[allow(clippy::too_many_arguments)]
fn reveal_curve(circuit:&ChainCall,evidence:&[ChainEvidence],document:usize,owner:usize,slot:usize,fact:&GoldTriplet,alias:usize)->Result<[Reveal;5],String>{
    let endpoints=GoldTriplet::assignment(&fact.alternatives[alias]).endpoints;
    let condition=&evidence[document];
    let mut evidence=evidence.to_vec();
    let mut curve=[Reveal::default();5];
    for (k,point) in curve.iter_mut().enumerate() {
        if k>0 && matches!(condition.fields[slot][k],FieldEvidence::Hidden) {
            evidence[document].fields[slot][k]=FieldEvidence::EndpointValues(vec![endpoints[k-1]]);
        }
        let marginals=circuit.marginals(&evidence);
        let [rows,queries,labels]=marginals.relation.dims();
        let values=marginals.relation.reshape([rows*queries,labels]).slice([owner..owner+1,0..labels]).into_data()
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
    /// The document in physical `row` of `context` (one document per row).
    pub(crate) fn new(config:&RelationExtractorConfig,example:&ProductionExample,context:&SourcePointerContext,row:usize)->Result<Self,String>{
        let doc=Document{example:0,row,document:0,first_token:0};
        let identities=gold_identities(example,config)?;
        let gold=gold_triplets(example,config,context,&doc)?;
        let result=DocumentGoldLikelihood{labelled_facts:gold.len(),exhaustive:example.trusted_facts.is_some(),..Default::default()};
        Ok(Self{gold,identities,fixed:None,result,queries:GoldQueries::default()})
    }
    /// Measure the document of physical `row` on `step` (a call over any number of rows).
    pub(crate) fn measure(&mut self,call:usize,step:&TripletStep,state:&MaskedState,row:usize,supplied_mentions:Option<&[[PointerEndpoint;2]]>)->Result<(),String>{
        let documents=step.call.documents();
        let document=documents.iter().position(|document|document.row==row&&document.source_document==0)
            .ok_or("D9 circuit holds no document in the measured row")?;
        let queries=step.hidden.dims()[1];
        let slot_owners=documents[document].slots.iter().map(|&slot|row*queries+slot).collect::<Vec<_>>();
        let slots=slot_owners.len();
        // Hold out predicted hard observations for this read-only probe. The
        // actual state already conditions the frame; supplied restrictions stay.
        let condition=supplied_condition(step,state,document)?;
        if condition.supplied_endpoint_mentions.as_deref()!=supplied_mentions {
            return Err("D9 supplied mention inventory differs from the extraction law".into());
        }
        let mut evidence=documents.iter().map(|document|ChainEvidence::hidden(document.slots.len())).collect::<Vec<_>>();
        evidence[document]=condition;
        let matched=matched_aliases(step,&evidence,&PlacementMarginals::new(),document,&self.gold,&[])?;
        let mut positions=vec![None;self.gold.len()];
        for (slot,target) in matched.into_iter().enumerate(){if let Some((fact,alias))=target {positions[fact]=Some((slot,alias));}}
        let fixed=self.fixed.get_or_insert_with(||positions.clone());
        let mut row_call=GoldCall{call,slots,decoding_temperature:step.call.temperature(),revealed_fields:slot_owners.iter()
            .map(|&owner|state.revealed_indices()[owner].iter().chain(&state.supplied_indices()[owner]).filter(|x|x.is_some()).count()).sum(),
            ..Default::default()};
        let unit=step.call.untempered();
        let mut denominators=[0.;2];
        let mut empties=Vec::new();
        self.queries.calls+=1;
        if slots>0 && !self.gold.is_empty() {
            self.queries.conditioning+=3;
            denominators=[scalar(unit.log_evidence(&evidence),document)?,scalar(step.call.log_evidence(&evidence),document)?];
            if denominators.iter().any(|x|!x.is_finite()){return Err("zero or invalid diagnostic conditioning probability".into());}
            empties=unit.marginals(&evidence).empty.into_data().convert::<f32>().try_to_vec::<f32>().map_err(|e|e.to_string())?;
        }
        let soft=state.soft_mask().filter(|mask|!mask.input_closed&&slot_owners.iter().any(|&owner|mask.present[owner]));
        let soft_rows=soft.filter(|_|fixed.iter().any(Option::is_some)).map(|mask|mask.relation.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())).transpose()?;
        for (index,fact) in self.gold.iter().enumerate(){
            let fixed_slot=fixed[index].map(|(slot,_)|slot);
            let rematched_slot=positions[index].map(|(slot,_)|slot);
            let reveal=fixed[index].filter(|(slot,_)|matches!(evidence[document].fields[*slot][0],FieldEvidence::Hidden));
            let input_soft_relation_argmax=reveal.and_then(|(slot,_)|{
                let mask=soft?;let owner=slot_owners[slot];
                if !mask.present[owner] || state.revealed_indices()[owner][0].is_some(){return None;}
                let width=mask.relation.dims()[2];let values=&soft_rows.as_ref()?[owner*width..(owner+1)*width];
                let (best,&max)=values.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1))?;
                values.iter().enumerate().all(|(i,p)|i==best||*p<max).then_some(best)
            });
            let score=|slot:usize|score_at(step,&unit,&evidence,document,denominators[0],fact,slot);
            let fixed=fixed_slot.map(score).transpose()?;
            let rematched=if rematched_slot==fixed_slot{fixed.clone()}else{rematched_slot.map(score).transpose()?};
            let decoding_fixed=fixed_slot.map(|slot|score_at(step,&step.call,&evidence,document,denominators[1],fact,slot)).transpose()?;
            if let Some(target)=&fixed {row_call.fixed_assigned+=1;row_call.fixed_log_p_sum+=target.log_p;}
            if let Some(target)=&rematched {row_call.rematched_assigned+=1;row_call.rematched_log_p_sum+=target.log_p;}
            if fixed_slot.zip(rematched_slot).is_some_and(|(a,b)|a!=b){row_call.rematched_moved_targets+=1;}
            let scored=usize::from(fixed_slot.is_some())*2+usize::from(rematched_slot.is_some()&&rematched_slot!=fixed_slot);
            self.queries.score_evaluations+=scored*fact.alternatives.len();
            self.queries.reveal_queries+=if reveal.is_some(){5}else{0};
            let empty=fixed_slot.map(|slot|f64::from(empties[slot_owners[slot]]));
            row_call.targets.push(GoldTarget{entity_triple:self.identities[index],fixed,rematched,decoding_fixed,
                fixed_slot_empty_probability:empty,fixed_slot_empty_log_p:empty.map(f64::ln),
                input_soft_relation_argmax,relation_reveal:reveal.map(|(slot,alias)|reveal_curve(&unit,&evidence,document,slot_owners[slot],slot,fact,alias)).transpose()?});
        }
        self.result.calls.push(row_call);
        Ok(())
    }
    pub(crate) fn finish(self)->DocumentGoldLikelihood{self.result}
}
