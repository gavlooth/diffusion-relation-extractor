//! Compact persistent tuple inventories and final-only complete-tuple scoring.
use super::*;
use burn::tensor::{Int, Bool};
use crate::gpu_sampling::GpuTupleProposals;

/// One EMPTY row plus at most sixteen proposals from each of ten rounds.
/// Append storage preserves logical IDs; expensive consumers use `compact()`.
#[derive(Debug, Clone)]
pub struct GpuCandidatePool {
    /// R, subject start/end token, object start/end token.
    pub coordinates: Tensor<3, Int>,
    pub byte_offsets: Tensor<3, Int>,
    /// Exact source byte coordinates, stored as I64.
    pub raw_spans: Tensor<3, Int>,
    pub valid: Tensor<2, Bool>,
    pub(super) feature_tokens:Tensor<3,Int>,
    /// Canonical byte offsets use I64; sampled byte_offsets remain I32.
    pub(super) feature_bytes:Tensor<3,Int>,
    pub(super) no_relation: usize,
    source: OnceLock<Arc<GpuPoolSource>>,
    sampling:OnceLock<Arc<GpuSamplingSource>>,
}

#[derive(Debug)]
pub(super) struct GpuPoolSource {
    pub(super) rows: Tensor<1, Int>,
    pub(super) documents: Tensor<1, Int>,
    pub(super) first: Tensor<1>,
    pub(super) length: Tensor<1>,
}

/// Device-only stable selection, shared by final scoring and likelihood groups.
/// Offsets include the final sentinel and preserve empty owner groups.
#[derive(Debug,Clone)]
pub struct CompactIndices {
    pub indices:Tensor<1,Int>,
    pub group_offsets:Tensor<1,Int>,
    pub count:usize,
}
impl CompactIndices {
    pub fn from_mask(mask:Tensor<2,Bool>)->Self {
        use burn::tensor::IntDType;
        let [groups,width]=mask.dims();let allocated=groups*width;
        let prefix=if allocated==0 {Tensor::<1,Int>::zeros([0],&mask.device()).cast(IntDType::I32)}else{
            mask.clone().reshape([allocated]).int().cast(IntDType::I32).cumsum(0)
        };
        Self::from_prefix(mask,prefix)
    }
    /// Reuse an existing global inclusive prefix of the flattened live mask.
    /// Callers may retain that same prefix for sorted-group inverse maps.
    pub fn from_prefix(mask:Tensor<2,Bool>,prefix:Tensor<1,Int>)->Self {
        use burn::tensor::{IntDType,IndexingUpdateOp};
        let [groups,width]=mask.dims();let device=mask.device();let allocated=groups*width;
        assert_eq!(prefix.dims(),[allocated]);
        let count=if allocated==0 {0}else{
            dre_core::profile::host_readback("compact_record_count",||prefix.clone().slice([allocated-1..allocated])
                .to_data().try_to_vec_as::<i64>()).expect("GPU compact allocation count")[0] as usize
        };
        let prefix=prefix.cast(IntDType::I32);
        let offsets=if allocated==0 {Tensor::<1,Int>::zeros([groups+1],&device).cast(IntDType::I32)}else{
            let ends=prefix.clone().reshape([groups,width]).slice([0..groups,width-1..width]).reshape([groups]);
            Tensor::cat(vec![Tensor::<1,Int>::zeros([1],&device).cast(IntDType::I32),ends],0)
        };
        assert!(count<=allocated,"compact count exceeds allocation");
        dre_core::profile::phase_values("compact_record_selection",&[allocated as f32,count as f32,groups as f32]);
        let indices=if count==0 {Tensor::<1,Int>::zeros([0],&device).cast(IntDType::I32)}else{
            let live=mask.reshape([allocated]);
            // Slot zero absorbs invalid rows, each contributing exactly zero.
            // Live destinations are unique, so integer Add preserves stability.
            let destinations=prefix.mask_fill(live.clone().bool_not(),0);
            let values=(Tensor::<1,Int>::arange(0..allocated as i64,&device).cast(IntDType::I32)+1)
                .mask_fill(live.bool_not(),0);
            Tensor::<1,Int>::zeros([count+1],&device).cast(IntDType::I32)
                .select_assign(0,destinations,values,IndexingUpdateOp::Add).slice([1..count+1])-1
        };
        Self{indices,group_offsets:offsets,count}
    }
}

fn cat_record_rows<const D:usize>(first:Tensor<D,Int>,second:Tensor<D,Int>)->Tensor<D,Int> {
    if first.dims()[0]==0 {second}else if second.dims()[0]==0 {first}else{Tensor::cat(vec![first,second],0)}
}

/// Compact raw tuples. IDs are logical append-storage IDs, never sorted row IDs.
/// Complete raw-alias unions are resolved by the shared immutable sampling source.
#[derive(Debug,Clone)]
pub struct GpuCompactRecords {
    pub owner_ids:Tensor<1,Int>,
    pub stable_ids:Tensor<1,Int>,
    pub coordinates:Tensor<2,Int>,
    pub byte_offsets:Tensor<2,Int>,
    pub raw_spans:Tensor<2,Int>,
    pub feature_tokens:Tensor<2,Int>,
    pub feature_bytes:Tensor<2,Int>,
    pub group_offsets:Tensor<1,Int>,
    pub count:usize,
}
impl GpuCompactRecords {
    /// Exact owner/raw-tuple union, retaining the first logical representation.
    /// Pool-first ownership is independent of sorting and every consumer gets an
    /// inverse map into the same union. Gold-only rows never mutate the pool.
    pub fn union(&self,extra:&Self)->(Self,Tensor<1,Int>,Tensor<1,Int>) {
        use burn::tensor::{IntDType,IndexingUpdateOp};
        let device=self.owner_ids.device();let n=self.count+extra.count;
        let owners=self.group_offsets.dims()[0]-1;
        assert_eq!(extra.group_offsets.dims(),[owners+1]);
        let ordinal=Tensor::<1,Int>::arange(0..n as i64,&device).cast(IntDType::I32);
        if n==0 {return (self.clone(),ordinal.clone(),ordinal);}
        let all_owners=cat_record_rows(self.owner_ids.clone(),extra.owner_ids.clone());
        let coordinates=cat_record_rows(self.coordinates.clone(),extra.coordinates.clone());
        let raw=cat_record_rows(self.raw_spans.clone(),extra.raw_spans.clone());
        let mut group=Tensor::<1,Int>::zeros([n],&device).cast(IntDType::I64);
        let mut columns=vec![all_owners.clone().cast(IntDType::I64),
            coordinates.clone().slice([0..n,0..1]).reshape([n]).cast(IntDType::I64)];
        for field in 0..4 {columns.push(raw.clone().slice([0..n,field..field+1]).reshape([n]));}
        let flags=|sorted:Tensor<1,Int>| {
            if n==1 {Tensor::<1,Int>::ones([1],&device).cast(IntDType::I32)}else{
                Tensor::cat(vec![Tensor::<1,Int>::ones([1],&device).cast(IntDType::I32),
                    sorted.clone().slice([1..n]).not_equal(sorted.slice([0..n-1])).int().cast(IntDType::I32)],0)
            }
        };
        // Rank each coordinate before combining prefix ranks. This avoids
        // overflow from packing wide raw byte offsets into mixed-radix keys.
        for column in columns {
            let (sorted,permutation)=column.sort_with_indices(0);
            let rank=flags(sorted).cumsum(0)-1;
            let rank=Tensor::<1,Int>::zeros([n],&device).cast(IntDType::I32)
                .select_assign(0,permutation.cast(IntDType::I32),rank,IndexingUpdateOp::Assign);
            let key=group*(n+1) as i64+rank.cast(IntDType::I64);
            let (sorted,permutation)=key.sort_with_indices(0);
            let rank=flags(sorted).cumsum(0)-1;
            group=Tensor::<1,Int>::zeros([n],&device).cast(IntDType::I32)
                .select_assign(0,permutation.cast(IntDType::I32),rank,IndexingUpdateOp::Assign).cast(IntDType::I64);
        }
        // A tie is always won by the first original row, not a backend sort tie.
        let (_,permutation)=(group.clone()*(n+1) as i64+ordinal.clone().cast(IntDType::I64)).sort_with_indices(0);
        let ordered_group=group.clone().select(0,permutation.clone());
        let first=flags(ordered_group.clone()).greater_elem(0);
        let representatives=Tensor::<1,Int>::zeros([n],&device).cast(IntDType::I32).select_assign(0,
            ordered_group.cast(IntDType::I32),(permutation.clone().cast(IntDType::I32)+1)
                .mask_fill(first.bool_not(),0),IndexingUpdateOp::Add)-1;
        let retain=ordinal.clone().equal(representatives.select(0,group.clone().cast(IntDType::I32)));
        let selected=CompactIndices::from_mask(retain.reshape([1,n]));let count=selected.count;
        let selected=selected.indices;
        let (_,order)=(all_owners.clone().select(0,selected.clone()).cast(IntDType::I64)*(n+1) as i64
            +selected.clone().cast(IntDType::I64)).sort_with_indices(0);
        let selected=selected.select(0,order);
        let selected_owners=all_owners.select(0,selected.clone());
        let group_to_row=Tensor::<1,Int>::zeros([n],&device).cast(IntDType::I32).select_assign(0,
            group.clone().select(0,selected.clone()).cast(IntDType::I32),
            Tensor::<1,Int>::arange(0..count as i64,&device).cast(IntDType::I32),IndexingUpdateOp::Assign);
        let inverse=group_to_row.select(0,group.cast(IntDType::I32));
        let counts=Tensor::<1,Int>::zeros([owners],&device).cast(IntDType::I32).select_assign(0,
            selected_owners.clone(),Tensor::<1,Int>::ones([count],&device).cast(IntDType::I32),IndexingUpdateOp::Add);
        let group_offsets=Tensor::cat(vec![Tensor::<1,Int>::zeros([1],&device).cast(IntDType::I32),counts.cumsum(0)],0);
        let gather=|a:Tensor<2,Int>,b:Tensor<2,Int>|cat_record_rows(a,b).select(0,selected.clone());
        let union=Self{
            owner_ids:selected_owners,stable_ids:cat_record_rows(self.stable_ids.clone(),extra.stable_ids.clone()).select(0,selected.clone()),
            coordinates:coordinates.select(0,selected.clone()),raw_spans:raw.select(0,selected.clone()),
            byte_offsets:gather(self.byte_offsets.clone(),extra.byte_offsets.clone()),
            feature_tokens:gather(self.feature_tokens.clone(),extra.feature_tokens.clone()),
            feature_bytes:gather(self.feature_bytes.clone(),extra.feature_bytes.clone()),group_offsets,count,
        };
        let empty=||Tensor::<1,Int>::zeros([0],&device).cast(IntDType::I32);
        let pool_inverse=if self.count==0 {empty()}else{inverse.clone().slice([0..self.count])};
        let extra_inverse=if extra.count==0 {empty()}else{inverse.slice([self.count..n])};
        (union,pool_inverse,extra_inverse)
    }
    fn materialize(&self,no_relation:usize)->Result<Vec<(usize,TripletCandidate)>,String> {
        let n=self.count;if n==0 {return Ok(Vec::new());}
        let packed=Tensor::cat(vec![self.owner_ids.clone().cast(burn::tensor::IntDType::I64),
            self.coordinates.clone().cast(burn::tensor::IntDType::I64).reshape([n*5]),
            self.byte_offsets.clone().cast(burn::tensor::IntDType::I64).reshape([n*4]),
            self.raw_spans.clone().reshape([n*4])],0);
        let data=dre_core::profile::host_readback("triplet_final_inventory",||packed.to_data().try_to_vec_as::<i64>())
            .map_err(|error|format!("{error:?}"))?;
        Ok((0..n).map(|index|{
            let relation=data[n+index*5] as usize;
            let tokens=std::array::from_fn(|field|data[n+index*5+field+1] as usize);
            let byte_offsets=std::array::from_fn(|field|data[n*6+index*4+field] as usize);
            let raw=std::array::from_fn::<_,4,_>(|field|data[n*10+index*4+field] as usize);
            let value=if relation==no_relation {TripletValue::Empty}else{TripletValue::Fact{
                subject:RawSpan{start:raw[0],end:raw[1]},relation,object:RawSpan{start:raw[2],end:raw[3]}}};
            (data[index] as usize,TripletCandidate{value,tokens,byte_offsets,probability:None})
        }).collect())
    }
}

#[cfg(test)]
#[path = "gpu_pool_tests.rs"]
mod tests;

impl GpuCandidatePool {
    pub fn new(plan: &SlotPlan, no_relation: usize, device: &Device) -> Self {
        let owners=plan.batch()*plan.slots_per_row();
        let active=(0..owners).map(|owner|plan.slot(owner/plan.slots_per_row(),owner%plan.slots_per_row()).is_some()).collect();
        let mut coordinates=vec![0i32;owners*5];
        for owner in 0..owners { coordinates[owner*5]=no_relation as i32; }
        Self { coordinates:int(coordinates,[owners,1,5],device), byte_offsets:Tensor::zeros([owners,1,4],device),
            raw_spans:Tensor::from_data(TensorData::new(vec![0i64;owners*4],[owners,1,4]),(device,burn::tensor::DType::I64)),
            valid:boolean(active,[owners,1],device),feature_tokens:Tensor::zeros([owners,1,4],device),
            feature_bytes:Tensor::<3,Int>::zeros([owners,1,4],device).cast(burn::tensor::IntDType::I64),no_relation,source:OnceLock::new(),sampling:OnceLock::new() }
    }
    pub fn capacity(&self)->usize { self.valid.dims()[1] }
    pub fn owners(&self)->usize { self.valid.dims()[0] }
    pub fn sampling_source(&self,context:&SourcePointerContext,supplied:Option<&[Vec<Vec<[usize;4]>>]>)->Result<&GpuSamplingSource,String> {
        if self.sampling.get().is_none() {
            let source=GpuSamplingSource::new(context,supplied)?;
            let _=self.sampling.set(Arc::new(source));
        }
        Ok(self.sampling.get().expect("source initialized").as_ref())
    }
    /// Share the physical microbatch's immutable raw-alias index with likelihood
    /// selection, including any supplied-span restriction carried by the round.
    pub fn sampling_source_for_round(&self,round:&TripletRound)->&GpuSamplingSource {
        self.sampling_source(&round.context,round.supplied_spans.as_ref().map(|spans|spans.spans.as_slice()))
            .expect("validated round source context")
    }
    pub fn raw(&self,field:usize)->Tensor<2,Int> {
        assert!(field<4); let [owners,capacity]=self.valid.dims();
        self.raw_spans.clone().slice([0..owners,0..capacity,field..field+1]).reshape([owners,capacity])
    }
    pub fn coordinate(&self,field:usize)->Tensor<2,Int> {
        assert!(field<5); let [owners,capacity]=self.valid.dims();
        self.coordinates.clone().slice([0..owners,0..capacity,field..field+1]).reshape([owners,capacity])
    }
    /// Deduplicate exact raw tuples, including within this draw batch, entirely
    /// on device. Only O(owners * new_draws * retained_draws) identity work.
    pub fn append(&mut self,draws:GpuTupleProposals) {
        let [owners,count,_]=draws.coordinates.dims();
        let tokens=draws.coordinates.clone().slice([0..owners,0..count,1..5]);
        let bytes=draws.byte_offsets.clone();
        self.append_canonical(draws,tokens,bytes);
    }
    pub fn append_canonical(&mut self,draws:GpuTupleProposals,feature_tokens:Tensor<3,Int>,feature_bytes:Tensor<3,Int>) {
        let [owners,new]=draws.valid.dims(); let old=self.capacity();
        assert_eq!(owners,self.owners()); assert!(new<=TRIPLET_DRAWS);
        assert!(old+new<=1+TRIPLET_ROUNDS*TRIPLET_DRAWS);
        let coordinates=Tensor::cat(vec![self.coordinates.clone(),draws.coordinates.clone()],1);
        let raw=Tensor::cat(vec![self.raw_spans.clone(),draws.raw_spans.clone()],1);
        let available=Tensor::cat(vec![self.valid.clone(),draws.valid.clone()],1);
        let capacity=old+new; let device=coordinates.device();
        let column=|tensor:Tensor<3,Int>,field:usize|tensor.slice([0..owners,0..capacity,field..field+1]).reshape([owners,capacity]);
        let relation=column(coordinates.clone(),0);
        let mut equal=relation.clone().slice([0..owners,old..capacity]).reshape([owners,new,1])
            .equal(relation.reshape([owners,1,capacity]));
        for field in 0..4 {
            let value=column(raw.clone(),field);
            equal=equal.bool_and(value.clone().slice([0..owners,old..capacity]).reshape([owners,new,1])
                .equal(value.reshape([owners,1,capacity])));
        }
        let earlier=Tensor::<1,Int>::arange(0..capacity as i64,&device).reshape([1,1,capacity])
            .lower(Tensor::<1,Int>::arange(old as i64..capacity as i64,&device).reshape([1,new,1]));
        let duplicate=equal.bool_and(earlier).bool_and(available.reshape([owners,1,capacity]))
            .int().sum_dim(2).greater_elem(0).reshape([owners,new]);
        // EMPTY is present once from initialization, never sampled into history.
        let positive=draws.coordinates.clone().slice([0..owners,0..new,0..1]).reshape([owners,new]).not_equal_elem(self.no_relation as i64);
        let valid=draws.valid.bool_and(duplicate.bool_not()).bool_and(positive);
        self.coordinates=coordinates; self.raw_spans=raw;
        self.byte_offsets=Tensor::cat(vec![self.byte_offsets.clone(),draws.byte_offsets],1);
        self.valid=Tensor::cat(vec![self.valid.clone(),valid],1);
        self.feature_tokens=Tensor::cat(vec![self.feature_tokens.clone(),feature_tokens],1);
        self.feature_bytes=Tensor::cat(vec![self.feature_bytes.clone(),feature_bytes.cast(burn::tensor::IntDType::I64)],1);
    }
    pub(super) fn source(&self,cache:&TripletSourceCache,context:&SourcePointerContext)->&GpuPoolSource {
        self.source.get_or_init(||Arc::new(GpuPoolSource::new(cache,context))).as_ref()
    }
    /// Stable logical IDs remain owner * append capacity + original draw column.
    /// Only the aggregate allocation count crosses the device boundary.
    pub fn compact(&self)->GpuCompactRecords {
        let [owners,capacity]=self.valid.dims();
        let selected=CompactIndices::from_mask(self.valid.clone());
        let indices=selected.indices.clone();
        let count=selected.count;
        GpuCompactRecords {
            owner_ids:indices.clone()/capacity as i64,stable_ids:indices.clone(),
            coordinates:self.coordinates.clone().reshape([owners*capacity,5]).select(0,indices.clone()),
            byte_offsets:self.byte_offsets.clone().reshape([owners*capacity,4]).select(0,indices.clone()),
            raw_spans:self.raw_spans.clone().reshape([owners*capacity,4]).select(0,indices.clone()),
            feature_tokens:self.feature_tokens.clone().reshape([owners*capacity,4]).select(0,indices.clone()),
            feature_bytes:self.feature_bytes.clone().reshape([owners*capacity,4]).select(0,indices),
            group_offsets:selected.group_offsets,count,
        }
    }
    /// The sole tuple download boundary, after the final refinement round.
    pub fn materialize(&self)->Result<Vec<(usize,TripletCandidate)>,String> {
        self.compact().materialize(self.no_relation)
    }
    pub fn materialize_scored(&self,scores:&GpuPoolScores)->Result<Vec<(usize,TripletCandidate,f32)>,String> {
        assert_eq!(scores.scores.dims(),[scores.records.count]);
        let count=scores.records.count;
        if count==0 {return Ok(Vec::new());}
        let energies=dre_core::profile::host_readback("triplet_final_scores",||Tensor::cat(vec![
            scores.scores.clone().inner(),scores.valid.clone().int().float().inner()],0).to_data().try_to_vec_as::<f32>())
            .map_err(|error|format!("{error:?}"))?;
        Ok(scores.records.materialize(self.no_relation)?.into_iter().enumerate()
            .filter(|(index,_)|energies[count+index]!=0.0)
            .map(|(index,(owner,candidate))|(owner,candidate,energies[index])).collect())
    }
}

/// Final shared-scorer energies. Tuple feature tiles are discarded immediately
/// rather than retaining an owners * pool * hidden tensor.
#[derive(Debug,Clone)]
pub struct GpuPoolScores {
    pub scores:Tensor<1>,
    pub valid:Tensor<1,Bool>,
    pub records:GpuCompactRecords,
}

/// Consumer maps preserve gold isolation while sharing exact record evaluation.
#[derive(Debug)]
pub struct GpuFinalScores {
    pub pool:Option<GpuPoolScores>,
    pub supervised:Tensor<1>,
    /// Same-round read-only root ratios, in the annotation consumer's row order.
    /// Pool-only extraction does not retain a matching table.
    pub supervised_root_log_ratios:Option<Tensor<2>>,
}

impl GpuPoolSource {
    fn new(cache:&TripletSourceCache,context:&SourcePointerContext)->Self {
        let queries=context.slot_documents[0].len();let owners=context.slot_documents.len()*queries;
        let device=context.values.device();
        let mut rows=Vec::with_capacity(owners);let mut documents=Vec::with_capacity(owners);
        let mut first=Vec::with_capacity(owners);let mut length=Vec::with_capacity(owners);
        for owner in 0..owners {
            let row=owner/queries;let query=owner%queries;rows.push(row as i32);
            let document=context.slot_documents[row][query];
            documents.push((cache.document_offsets[row]+document.unwrap_or(0)) as i32);
            let (lo,hi)=document.map(|document|context.document_ranges[row][document]).unwrap_or((0,0));
            first.push(lo as f32);length.push((hi-lo+1) as f32);
        }
        Self{rows:int(rows,[owners],&device),documents:int(documents,[owners],&device),
            first:float(first,[owners],&device),length:float(length,[owners],&device)}
    }
}

impl TripletRound {
    /// Read-only complete annotation likelihoods for initial assignment. This
    /// uses the same raw alias/end-state evaluator as final scorer matching,
    /// without preparing tuple MLP parameters, source spans, or an SP2 tape.
    pub fn candidate_root_log_ratios(&self,pool:&GpuCandidatePool,
        records:&[(usize,TripletCandidate)])->Tensor<2>{
        let device=self.hidden.device();
        if records.is_empty(){return Tensor::zeros([0,self.circuit.root_states()],&device);}
        let own=self.read_only_own();let device=own.hidden.device();let count=records.len();
        let mut owners=Vec::with_capacity(count);let mut relations=Vec::with_capacity(count);
        let mut raw=Vec::with_capacity(count*4);
        for &(owner,candidate) in records {
            owners.push(owner as i32);
            match candidate.value{
                TripletValue::Empty=>{relations.push(self.no_relation as i32);raw.extend([0i64;4]);}
                TripletValue::Fact{subject,relation,object}=>{
                    relations.push(relation as i32);
                    raw.extend([subject.start,subject.end,object.start,object.end].map(|value|value as i64));
                }
            }
        }
        let owners=int(owners,[count],&device);let relations=int(relations,[count],&device);
        let raw=Tensor::<2,Int>::from_data(TensorData::new(raw,[count,4]),(&device,burn::tensor::DType::I64));
        let valid=Tensor::<1,Int>::ones([count],&device).not_equal_elem(0);
        pool.sampling_source_for_round(own).raw_event_root_log_ratios(own.prepared_own(),&owners,&relations,&raw,&valid,
            own.byte_projection(),&own.context,own.byte_log_evidence.as_ref(),self.no_relation)
    }
}

impl TripletDenoiser {
    /// Source annotations are uploaded separately, never appended to history.
    fn annotation_records(&self,context:&SourcePointerContext,records:&[(usize,TripletCandidate)],
        no_relation:usize)->GpuCompactRecords {
        use burn::tensor::IntDType;
        let queries=context.slot_documents[0].len();let owners=context.slot_documents.len()*queries;
        let n=records.len();let device=context.values.device();
        let mut owner_ids=Vec::with_capacity(n);let mut coordinates=Vec::with_capacity(5*n);
        let mut bytes=Vec::with_capacity(4*n);let mut raw=Vec::with_capacity(4*n);
        let mut tokens=Vec::with_capacity(4*n);let mut geometry=Vec::with_capacity(4*n);
        let mut counts=vec![0i32;owners];
        let mut addresses=std::collections::BTreeMap::new();
        for &(owner,candidate) in records {
            let row=owner/queries;let query=owner%queries;
            let document=context.slot_documents[row][query].expect("annotation belongs to source");
            owner_ids.push(owner as i32);counts[owner]+=1;
            let (relation,spans)=match candidate.value {
                TripletValue::Empty=>(no_relation,None),
                TripletValue::Fact{subject,relation,object}=>(relation,Some([subject,object])),
            };
            coordinates.push(relation as i32);coordinates.extend(candidate.tokens.map(|v|v as i32));
            bytes.extend(candidate.byte_offsets.map(|v|v as i32));
            if let Some(spans)=spans {
                raw.extend([spans[0].start,spans[0].end,spans[1].start,spans[1].end].map(|v|v as i64));
                for span in spans {
                    let address=*addresses.entry((row,document,span))
                        .or_insert_with(||Self::tuple_span(context,row,query,span));
                    tokens.extend([address[2] as i32,address[3] as i32]);
                    geometry.extend([address[4] as i64,address[5] as i64]);
                }
            }else{raw.extend([0i64;4]);tokens.extend([0i32;4]);geometry.extend([0i64;4]);}
        }
        let mut offsets=Vec::with_capacity(owners+1);offsets.push(0);
        for count in counts{offsets.push(offsets.last().copied().unwrap()+count);}
        GpuCompactRecords{
            owner_ids:int(owner_ids,[n],&device),stable_ids:Tensor::<1,Int>::arange(0..n as i64,&device).cast(IntDType::I32),
            coordinates:int(coordinates,[n,5],&device),
            byte_offsets:int(bytes,[n,4],&device),
            raw_spans:Tensor::from_data(TensorData::new(raw,[n,4]),(&device,burn::tensor::DType::I64)),
            feature_tokens:int(tokens,[n,4],&device),
            feature_bytes:Tensor::from_data(TensorData::new(geometry,[n,4]),(&device,burn::tensor::DType::I64)),
            group_offsets:int(offsets,[owners+1],&device),count:n,
        }
    }
    pub fn score_candidate_pool(&self,cache:&TripletSourceCache,context:&SourcePointerContext,round:&TripletRound,
        pool:&GpuCandidatePool)->GpuPoolScores {
        self.score_record_union(cache,context,round,Some(pool),&[]).pool.expect("retained pool")
    }
    /// A single live owner/raw union supplies pool, matching, and supervised loss.
    /// Matching detaches only its readout; replay retains compact exact backward
    /// state and all tiles reduce into one canonical source-span graph.
    pub fn score_record_union(&self,cache:&TripletSourceCache,context:&SourcePointerContext,round:&TripletRound,
        pool:Option<&GpuCandidatePool>,records:&[(usize,TripletCandidate)])->GpuFinalScores {
        let device=round.hidden.device();
        if pool.is_none()&&records.is_empty(){
            return GpuFinalScores{pool:None,supervised:Tensor::zeros([0],&device),supervised_root_log_ratios:None};
        }
        let retained=pool.map(GpuCandidatePool::compact);
        let (inventory,pool_inverse,extra_inverse)=if let Some(retained)=retained.as_ref(){
            if records.is_empty() {
                let unused=Tensor::<1,Int>::zeros([0],&device);
                (retained.clone(),unused.clone(),unused)
            }else{retained.union(&self.annotation_records(context,records,round.no_relation))}
        }else{
            let empty=self.annotation_records(context,&[],round.no_relation);
            empty.union(&self.annotation_records(context,records,round.no_relation))
        };
        let count=inventory.count;
        if count==0 {
            return GpuFinalScores{pool:retained.map(|records|GpuPoolScores{
                scores:Tensor::zeros([0],&device),valid:boolean(Vec::new(),[0],&device),records}),
                supervised:Tensor::zeros([records.len()],&device),supervised_root_log_ratios:None};
        }
        let own=round.read_only_own();
        let owned_source;
        let source=if let Some(pool)=pool{pool.source(cache,context)}else{
            owned_source=GpuPoolSource::new(cache,context);&owned_source
        };
        let owned_sampling;
        let supplied=own.supplied_spans.as_ref().map(|spans|spans.spans.as_slice());
        let sampling=if let Some(pool)=pool{pool.sampling_source(&own.context,supplied).expect("validated source")}else{
            owned_sampling=GpuSamplingSource::new(&own.context,supplied).expect("validated source");&owned_sampling
        };
        let valid=Tensor::<1,Int>::ones([count],&device).not_equal_elem(0);
        let relation=inventory.coordinates.clone().slice([0..count,0..1]).reshape([count]);
        let events=sampling.raw_event_evaluation(own.prepared_own(),&inventory.owner_ids,&relation,
            &inventory.raw_spans,&valid,own.byte_projection(),&own.context,own.byte_log_evidence.as_ref(),round.no_relation);
        let logp=events.log_probs;
        let possible=logp.clone().equal_elem(f32::NEG_INFINITY).bool_not();
        let logp=if device.is_autodiff(){logp.autodiff().detach()}else{logp};
        let coordinate=|field:usize|inventory.feature_tokens.clone().slice([0..count,field..field+1])
            .reshape([count]).clamp(0,context.none.saturating_sub(1) as i64);
        let addresses=Tensor::stack(vec![
            source.rows.clone().select(0,inventory.owner_ids.clone()),inventory.owner_ids.clone(),
            source.documents.clone().select(0,inventory.owner_ids.clone()),relation,
            coordinate(0),coordinate(1),coordinate(2),coordinate(3)],1);
        let source_phase=dre_core::profile::phase("scorer.source_span_prepare",||device.clone());
        let replay=round.scorer_replay(self,cache,context);
        let spans=replay.prepare_spans(&addresses,&possible);
        drop(source_phase);
        let tile=super::gpu_scorer_replay::MAX_REPLAY_ROWS;
        let (scalar_elements,index_elements)=replay.retained_record_elements(count);
        dre_core::profile::phase_values("scorer_replay_shape",&[
            source.rows.dims()[0] as f32,count as f32,tile.min(count) as f32,
            spans.unique_count as f32,(2*count) as f32,scalar_elements as f32,index_elements as f32,replay.parameter_elements() as f32,0.0]);
        let base=source.first.clone().select(0,inventory.owner_ids.clone());
        let length=source.length.clone().select(0,inventory.owner_ids.clone());
        let mut fields=Vec::with_capacity(8);
        for field in 0..4 {
            fields.push((addresses.clone().slice([0..count,4+field..5+field]).reshape([count]).float()-base.clone())/length.clone());
        }
        for field in 0..4 {
            fields.push(inventory.feature_bytes.clone().slice([0..count,field..field+1]).reshape([count]).float());
        }
        // Exactly one autodiff node owns the complete union. Its bounded internal
        // replay tiles accumulate five adjoints before the one source-SP2 VJP.
        let scores={
            let _phase=dre_core::profile::phase("scorer.mlp_replay_forward",||device.clone());
            replay.evaluate(&spans,0..count,addresses,Tensor::stack(fields,1),logp,possible.clone())
        };
        if records.is_empty(){
            return GpuFinalScores{pool:retained.map(|records|GpuPoolScores{scores,valid:possible,records}),
                supervised:Tensor::zeros([0],&device),supervised_root_log_ratios:None};
        }
        GpuFinalScores{
            pool:retained.map(|records|GpuPoolScores{
                scores:scores.clone().select(0,pool_inverse.clone()),
                valid:possible.select(0,pool_inverse),records}),
            supervised:scores.select(0,extra_inverse.clone()),
            supervised_root_log_ratios:Some(events.root_log_ratios.select(0,extra_inverse)),
        }
    }
}
