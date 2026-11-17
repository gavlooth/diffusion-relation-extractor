//! Semantic query compilation and exact intrinsic flows for raw task events.
use super::*;
use crate::joint_circuit::LogCircuitFlows;
use std::collections::BTreeSet;

#[derive(Clone,Copy)]
struct AxisSupport {fixed:Option<usize>,count:usize}
impl AxisSupport {
    fn contains(self,value:usize)->bool {self.count>0&&self.fixed.map_or(value<self.count,|fixed|value==fixed)}
    fn singleton(self)->Option<usize> {if self.count==1 {Some(self.fixed.unwrap_or(0))}else{None}}
}
enum RoleSupport {Independent([AxisSupport;2]),Inventory(BTreeSet<[usize;2]>)}
impl RoleSupport {
    fn count(&self)->Option<usize> {match self {
        Self::Independent(axes)=>axes[0].count.checked_mul(axes[1].count),
        Self::Inventory(pairs)=>Some(pairs.len()),
    }}
    fn contains(&self,pair:[usize;2])->bool {match self {
        Self::Independent(axes)=>axes[0].contains(pair[0])&&axes[1].contains(pair[1]),Self::Inventory(pairs)=>pairs.contains(&pair),
    }}
    fn singleton(&self)->Option<[usize;2]> {match self {
        Self::Independent(axes)=>Some([axes[0].singleton()?,axes[1].singleton()?]),
        Self::Inventory(pairs)=>if pairs.len()==1 {pairs.first().copied()}else{None},
    }}
}
struct Support {empty:bool,relations:BTreeSet<usize>,roles:[RoleSupport;2]}
impl Support {
    // Overflow means strictly more events than any materialized union can contain,
    // not an invalid support. Keep zero and singleton tests exact.
    fn positive_count(&self)->Option<usize> {
        let counts=[Some(self.relations.len()),self.roles[0].count(),self.roles[1].count()];
        if counts.contains(&Some(0)) {return Some(0);}
        counts.into_iter().try_fold(1usize,|n,count|n.checked_mul(count?))
    }
    fn contains(&self,value:[usize;5])->bool {
        self.relations.contains(&value[0])&&self.roles[0].contains([value[1],value[2]])&&self.roles[1].contains([value[3],value[4]])
    }
}
/// Index each alternative once, preserving its original order within its group.
fn alternative_rows(groups:usize,ids:&[i64])->Vec<Vec<usize>> {
    let mut rows=vec![Vec::new();groups];
    for (row,&group) in ids.iter().enumerate() {rows[group as usize].push(row);}
    rows
}

impl TripletStep {
    fn flow_support(&self,owner:usize,known:[bool;5])->Result<Support,String> {
        let reference=self.flow_reference.as_ref().ok_or("raw flow query requires canonical field reference metadata")?;
        let relations=self.flow_relation_supports.as_ref().ok_or("raw flow query requires canonical legal relation supports")?;
        let [_,queries,_]=self.hidden.dims();let row=owner/queries;let query=owner%queries;
        let document=self.context.slot_documents.get(row).and_then(|row|row.get(query)).copied().flatten()
            .ok_or("raw flow query addresses padding or an out-of-range owner")?;
        let exact=self.canonical_supplied.as_ref().map_or([None;5],|exact|exact[owner]);
        let active=exact[1..].iter().any(Option::is_some);
        let allowed=relations[owner].iter().copied().filter(|&label|exact[0].is_none_or(|fixed|fixed==label)).collect::<Vec<_>>();
        let empty=!active&&allowed.contains(&self.no_relation);
        let positive=allowed.into_iter().filter(|&label|label!=self.no_relation);
        let relations=positive.map(|label|if known[0]{label}else{0}).collect();
        let roles=if let Some(supplied)=&self.supplied_spans {
            std::array::from_fn(|role| {
                let mut pairs=BTreeSet::new();
                for span in &supplied.spans[row][document] {
                    let pair=[PointerEndpoint {token:span[0],byte_offset:span[2]},PointerEndpoint {token:span[1],byte_offset:span[3]}];
                    let (Some(start),Some(end))=(reference.canonical_index(owner,pair[0]),reference.canonical_index(owner,pair[1]))else{continue;};
                    let pair=[start,end];
                    if (0..2).any(|side|exact[1+role*2+side].is_some_and(|fixed|fixed!=pair[side])) {continue;}
                    pairs.insert(std::array::from_fn(|side|if known[1+role*2+side]{pair[side]}else{0}));
                }
                RoleSupport::Inventory(pairs)
            })
        }else {
            std::array::from_fn(|role|RoleSupport::Independent(std::array::from_fn(|side| {
                let field=1+role*2+side;let n=reference.none_index(owner)+1;
                if exact[field].is_some_and(|fixed|fixed>=n) {return AxisSupport {fixed:None,count:0};}
                if !known[field] {AxisSupport {fixed:Some(0),count:1}}
                else {AxisSupport {fixed:exact[field],count:if exact[field].is_some(){1}else{n}}}
            })))
        };
        Ok(Support {empty,relations,roles})
    }
    fn informative_raw_groups(&self,gold:&JointGoldEvents,bytes:&[Vec<[usize;4]>])->Result<Vec<bool>,String> {
        if gold.groups==0 {return Ok(Vec::new());}
        let reference=self.flow_reference.as_ref().ok_or("raw flow query requires canonical field reference metadata")?;
        let mut informative=Vec::with_capacity(gold.groups);
        let grouped=alternative_rows(gold.groups,gold.alternative_groups());
        for (group,rows) in grouped.into_iter().enumerate() {
            let owner=gold.queries()[rows[0]] as usize;let known:[bool;5]=gold.known_fields()[group*5..group*5+5].try_into().unwrap();
            let support=self.flow_support(owner,known)?;let count=support.positive_count();
            let empty_covered=!support.empty||(!known[1..].iter().any(|&known|known)&&rows.iter().any(|&row|!known[0]||gold.coordinates()[row*5] as usize==self.no_relation));
            let mut covered=BTreeSet::new();
            for row in rows {
                let coordinates=&gold.coordinates()[row*5..row*5+5];
                if known[0]&&coordinates[0] as usize==self.no_relation {continue;}
                let mut insert=|byte:[usize;4]| {
                    let mut value=[0;5];value[0]=if known[0]{coordinates[0] as usize}else{0};
                    for field in 1..5 {if known[field] {
                        let endpoint=PointerEndpoint {token:coordinates[field] as usize,byte_offset:byte[field-1]};
                        let Some(canonical)=reference.canonical_index(owner,endpoint)else{return;};value[field]=canonical;
                    }}
                    if support.contains(value) {covered.insert(value);}
                };
                if known[1..].iter().any(|&known|known) {for &byte in &bytes[row] {insert(byte);}}
                else {insert([0;4]);}
            }
            informative.push(!(empty_covered&&Some(covered.len())==count));
        }
        Ok(informative)
    }
    /// The unchanged attached raw-document log likelihood and canonical Eq.(9)
    /// channels. Seeds are LOG nonnegative coefficients; None is host-proven zero.
    /// Identity groups are compiled away using immutable support, never NLL bits.
    pub fn document_raw_event_log_probability_and_flows(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>],
        log_reward:Option<&Tensor<2>>,log_penalty:Option<&Tensor<2>>)->Result<(Tensor<2>,LogCircuitFlows),String> {
        let (gold,bytes)=self.canonical_raw_events(gold,byte_alternatives)?;
        let informative=self.informative_raw_groups(&gold,&bytes)?;let factors=self.raw_log_factors(&gold,&bytes);
        Ok(self.prepared().joint_event_log_probability_and_flows(&gold,&factors,&informative,log_reward,log_penalty))
    }
    /// Independent raw union queries retain the complete shared-root posterior.
    pub fn raw_event_log_probability_and_flows(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>],
        log_reward:Option<&Tensor<1>>,log_penalty:Option<&Tensor<1>>)->Result<(Tensor<1>,LogCircuitFlows),String> {
        let (gold,bytes)=self.canonical_raw_events(gold,byte_alternatives)?;
        let informative=self.informative_raw_groups(&gold,&bytes)?;let factors=self.raw_log_factors(&gold,&bytes);
        Ok(self.prepared().event_log_probability_and_flows(&gold,&factors,&informative,log_reward,log_penalty))
    }
    /// Complete compact GPU raw tuples use the likelihood's exact alias metadata.
    /// No candidate tensor is downloaded to decide semantic identity.
    pub fn selected_raw_tuple_log_probability_and_flows(&self,sampling:&GpuSamplingSource,owners:&Tensor<1,Int>,
        relations:&Tensor<1,Int>,raw_spans:&Tensor<2,Int>,log_reward:Option<&Tensor<1>>,log_penalty:Option<&Tensor<1>>)
        ->Result<(Tensor<1>,LogCircuitFlows),String> {
        let query=self.selected_raw_tuple_query(sampling,owners,relations,raw_spans)?;
        let flows=query.circuit_flows(log_reward,log_penalty);Ok((query.log_probability,flows))
    }
    /// Retain the original attached scalar and its roundoff/alias metadata.
    /// Negative auxiliaries derive their log penalty from this same record.
    pub fn selected_raw_tuple_query(&self,sampling:&GpuSamplingSource,owners:&Tensor<1,Int>,
        relations:&Tensor<1,Int>,raw_spans:&Tensor<2,Int>)->Result<crate::gpu_sampling::RawTupleFlowQuery,String> {
        let [batch,queries,_]=self.hidden.dims();let owner_count=batch*queries;let count=owners.dims()[0];let device=self.hidden.device();
        if count==0 {return Ok(sampling.raw_event_query(self.prepared(),owners,relations,raw_spans,
            &boolean(vec![],[0],&device),self.byte_projection(),&self.context,self.byte_log_evidence.as_ref(),self.no_relation,
            &boolean(vec![],[0],&device)));}
        let reference=self.flow_reference.as_ref().ok_or("raw flow query requires canonical field reference metadata")?;
        let mut empty_identity=Vec::with_capacity(owner_count);let mut unique=Vec::<i64>::with_capacity(owner_count*5);
        for owner in 0..owner_count {
            if self.context.slot_documents[owner/queries][owner%queries].is_none() {empty_identity.push(false);unique.extend([-1;5]);continue;}
            let support=self.flow_support(owner,[true;5])?;let positive=support.positive_count();
            empty_identity.push(support.empty&&positive==Some(0));
            let singleton=if !support.empty&&positive==Some(1) {
                let relation=*support.relations.first().unwrap();let subject=support.roles[0].singleton().unwrap();let object=support.roles[1].singleton().unwrap();
                let endpoints=[subject[0],subject[1],object[0],object[1]];
                let mut value=[-1i64;5];value[0]=relation as i64;let mut valid=true;
                for field in 0..4 {
                    let aliases=reference.aliases(owner,endpoints[field]);
                    let raw=aliases.first().and_then(|&point|self.context.raw_offset(owner/queries,point));
                    if let Some(raw)=raw {value[field+1]=i64::try_from(raw).map_err(|_|"raw boundary exceeds i64")?;}else{valid=false;}
                }
                valid.then_some(value)
            }else{None};
            unique.extend(singleton.unwrap_or([-1;5]));
        }
        let valid=owners.clone().greater_equal_elem(0).bool_and(owners.clone().lower_elem(owner_count as i64));
        let safe=owners.clone().mask_fill(valid.clone().bool_not(),0);
        let empty=relations.clone().equal_elem(self.no_relation as i64).bool_and(boolean(empty_identity,[owner_count],&device).select(0,safe.clone()));
        let expected=Tensor::<2,Int>::from_data(burn::tensor::TensorData::new(unique,[owner_count,5]),(&device,burn::tensor::DType::I64)).select(0,safe.clone());
        let positive=expected.clone().slice([0..count,0..1]).reshape([count]).greater_equal_elem(0)
            .bool_and(expected.clone().slice([0..count,0..1]).reshape([count]).equal(relations.clone().cast(burn::tensor::IntDType::I64)))
            .bool_and(expected.slice([0..count,1..5]).equal(raw_spans.clone()).all_dim(1).reshape([count]));
        let informative=empty.bool_or(positive).bool_not();
        Ok(sampling.raw_event_query(self.prepared(),&safe,relations,raw_spans,&valid,self.byte_projection(),&self.context,
            self.byte_log_evidence.as_ref(),self.no_relation,&informative))
    }
}

#[cfg(test)]
mod support_tests {
    use super::*;
    #[test]
    fn large_canonical_support_is_informative_without_cardinality_overflow() {
        let role=||RoleSupport::Independent([AxisSupport{fixed:None,count:21000};2]);
        let mut support=Support{empty:true,relations:(0..96).collect(),roles:[role(),role()]};
        assert_eq!(support.positive_count(),None);
        assert!(support.contains([95,20999,20999,20999,20999]));
        assert_ne!(support.positive_count(),Some(1));
        support.relations.clear();
        assert_eq!(support.positive_count(),Some(0));
        let role=||RoleSupport::Independent([AxisSupport{fixed:Some(7),count:1};2]);
        support=Support{empty:false,relations:[3].into(),roles:[role(),role()]};
        assert_eq!(support.positive_count(),Some(1));
    }
    #[test]
    fn linear_group_index_matches_rescan_with_interleaved_alternatives() {
        let ids=(0..65530).map(|row|((row*17)%19885) as i64).collect::<Vec<_>>();
        let grouped=alternative_rows(19885,&ids);
        for group in [0,1,17,19884] {
            assert_eq!(grouped[group],ids.iter().enumerate()
                .filter_map(|(row,&id)|(id as usize==group).then_some(row)).collect::<Vec<_>>());
        }
        assert_eq!(grouped.iter().map(Vec::len).sum::<usize>(),ids.len());
        for (group,rows) in grouped.iter().enumerate() {
            assert!(rows.windows(2).all(|pair|pair[0]<pair[1]));
            assert!(rows.iter().all(|&row|ids[row] as usize==group));
        }
    }
}
