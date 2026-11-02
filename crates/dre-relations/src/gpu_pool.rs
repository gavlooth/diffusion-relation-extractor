//! Compact persistent tuple inventories and tiled complete-tuple feedback.
use super::*;
use burn::tensor::{Int, Bool};
use crate::gpu_sampling::GpuTupleProposals;

/// One EMPTY row plus at most sixteen proposals from each of ten rounds.
/// Invalid and duplicate rows remain masked; no candidate is ranked away.
#[derive(Debug, Clone)]
pub struct GpuCandidatePool {
    /// R, subject start/end token, object start/end token.
    pub coordinates: Tensor<3, Int>,
    pub byte_offsets: Tensor<3, Int>,
    /// Exact source byte coordinates, stored as I64.
    pub raw_spans: Tensor<3, Int>,
    pub valid: Tensor<2, Bool>,
    feature_tokens:Tensor<3,Int>,
    /// Canonical byte offsets use I64; sampled byte_offsets remain I32.
    feature_bytes:Tensor<3,Int>,
    no_relation: usize,
    source: OnceLock<Arc<GpuPoolSource>>,
    sampling:OnceLock<Arc<GpuSamplingSource>>,
}

#[derive(Debug)]
struct GpuPoolSource {
    rows: Tensor<1, Int>,
    documents: Tensor<1, Int>,
    first: Tensor<1>,
    length: Tensor<1>,
}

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
    pub(super) fn sampling_source(&self,context:&SourcePointerContext,supplied:Option<&[Vec<Vec<[usize;4]>>]>)->Result<&GpuSamplingSource,String> {
        if self.sampling.get().is_none() {
            let source=GpuSamplingSource::new(context,supplied)?;
            let _=self.sampling.set(Arc::new(source));
        }
        Ok(self.sampling.get().expect("source initialized").as_ref())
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
    fn source(&self,cache:&TripletSourceCache,context:&SourcePointerContext)->&GpuPoolSource {
        self.source.get_or_init(|| {
            let queries=context.slot_documents[0].len(); let device=context.values.device();
            let mut rows=Vec::with_capacity(self.owners());let mut documents=Vec::with_capacity(self.owners());
            let mut first=Vec::with_capacity(self.owners());let mut length=Vec::with_capacity(self.owners());
            for owner in 0..self.owners() {
                let row=owner/queries;let query=owner%queries;rows.push(row as i32);
                let document=context.slot_documents[row][query];
                documents.push((cache.document_offsets[row]+document.unwrap_or(0)) as i32);
                let (lo,hi)=document.map(|document|context.document_ranges[row][document]).unwrap_or((0,0));
                first.push(lo as f32);length.push((hi-lo+1) as f32);
            }
            Arc::new(GpuPoolSource{rows:int(rows,[self.owners()],&device),documents:int(documents,[self.owners()],&device),
                first:float(first,[self.owners()],&device),length:float(length,[self.owners()],&device)})
        }).as_ref()
    }
    /// The sole inventory download boundary, after the final refinement round.
    pub fn materialize(&self)->Result<Vec<(usize,TripletCandidate)>,String> {
        Ok(self.materialize_indexed(self.valid.clone())?.into_iter().map(|(index,candidate)|(index/self.capacity(),candidate)).collect())
    }
    fn materialize_indexed(&self,valid:Tensor<2,Bool>)->Result<Vec<(usize,TripletCandidate)>,String> {
        let [owners,capacity]=self.valid.dims();let count=owners*capacity;
        let packed=Tensor::cat(vec![self.coordinates.clone().cast(burn::tensor::IntDType::I64).reshape([count*5]),
            self.byte_offsets.clone().cast(burn::tensor::IntDType::I64).reshape([count*4]),
            self.raw_spans.clone().reshape([count*4]),valid.int().cast(burn::tensor::IntDType::I64).reshape([count])],0);
        let data=dre_core::profile::host_readback("triplet_final_inventory",||packed.to_data().try_to_vec_as::<i64>()).map_err(|error|format!("{error:?}"))?;
        let mut records=Vec::new();
        for index in 0..count {
            if data[count*13+index]==0 {continue;}
            let relation=data[index*5] as usize;
            let tokens=std::array::from_fn(|field|data[index*5+field+1] as usize);
            let byte_offsets=std::array::from_fn(|field|data[count*5+index*4+field] as usize);
            let raw=std::array::from_fn::<_,4,_>(|field|data[count*9+index*4+field] as usize);
            let value=if relation==self.no_relation {TripletValue::Empty}else{TripletValue::Fact {
                subject:RawSpan{start:raw[0],end:raw[1]},relation,object:RawSpan{start:raw[2],end:raw[3]}}};
            records.push((index,TripletCandidate{value,tokens,byte_offsets,probability:None}));
        }
        Ok(records)
    }
    /// Final-only inventory and aligned energies; invalid holes never disturb
    /// the record/score correspondence and no host rescoring is required.
    pub fn materialize_scored(&self,scores:&GpuPoolScores)->Result<Vec<(usize,TripletCandidate,f32)>,String> {
        assert_eq!(scores.scores.dims(),self.valid.dims());
        let energies=dre_core::profile::host_readback("triplet_final_scores",||scores.scores.clone().inner().to_data().try_to_vec_as::<f32>())
            .map_err(|error|format!("{error:?}"))?;
        let records=self.materialize_indexed(scores.valid.clone())?;
        Ok(records.into_iter().map(|(index,candidate)|(index/self.capacity(),candidate,energies[index])).collect())
    }
}

/// Shared scorer output. Tuple feature tiles are reduced immediately rather
/// than retaining an owners * pool * hidden tensor (multi-GB at production Q).
#[derive(Debug,Clone)]
pub struct GpuPoolScores {
    pub scores:Tensor<2>,
    pub valid:Tensor<2,Bool>,
    /// Softmax-weighted embeddings of COMPLETE tuples, including EMPTY.
    pub feedback:Tensor<2>,
}

impl TripletDenoiser {
    pub fn score_candidate_pool(&self,cache:&TripletSourceCache,context:&SourcePointerContext,round:&TripletRound,pool:&GpuCandidatePool)->GpuPoolScores {
        let hidden=&round.hidden;let [batch,queries,_]=hidden.dims();let owners=batch*queries;let capacity=pool.capacity();let device=hidden.device();
        assert_eq!(owners,pool.owners());
        let own=round.read_only_own();
        let sampling=pool.sampling_source(&own.context,own.supplied_spans.as_ref().map(|spans|spans.spans.as_slice())).expect("validated source context");
        let owner_ids=Tensor::<1,Int>::arange(0..owners as i64,&own.hidden.device()).reshape([owners,1]).expand([owners,capacity]).reshape([owners*capacity]);
        let relation=pool.coordinate(0).mask_fill(pool.valid.clone().bool_not(),pool.no_relation as i64);
        let logp=sampling.raw_event_log_probs(own.prepared_own(),&owner_ids,&relation.reshape([owners*capacity]),
            &pool.raw_spans.clone().reshape([owners*capacity,4]),&pool.valid.clone().reshape([owners*capacity]),
            own.byte_projection(),&own.context,own.byte_log_evidence.as_ref(),pool.no_relation,capacity).reshape([owners,capacity]);
        let possible=pool.valid.clone().bool_and(logp.clone().equal_elem(f32::NEG_INFINITY).bool_not());
        // Read-only exact circuit feature. Only the shared MLP input row gets
        // its feature gradient; no candidate-event tape is retained upstream.
        let logp=if device.is_autodiff(){logp.autodiff().detach()}else{logp};
        let replay=round.scorer_replay(self,cache,context);
        let source=pool.source(cache,context);
        let records=owners*capacity;
        let all_owners=Tensor::<1,Int>::arange(0..owners as i64,&device).reshape([owners,1]).expand([owners,capacity]).reshape([records]);
        let coordinate=|field:usize|pool.feature_tokens.clone().slice([0..owners,0..capacity,field..field+1]).reshape([records])
            .clamp(0,context.none.saturating_sub(1) as i64);
        let addresses=Tensor::stack(vec![source.rows.clone().select(0,all_owners.clone()),all_owners.clone(),
            source.documents.clone().select(0,all_owners),pool.coordinate(0).reshape([records]),
            coordinate(0),coordinate(1),coordinate(2),coordinate(3)],1);
        // One GPU unique inventory for BOTH roles and ALL owners/candidates.
        // Its one host scalar is allocation metadata, never a record download.
        let spans=replay.prepare_spans(&addresses,&possible.clone().reshape([records]));
        let owner_tile=(super::gpu_scorer_replay::MAX_REPLAY_ROWS/capacity).max(1);
        let (scalar_elements,index_elements)=replay.retained_record_elements(records);
        // Owners, capacity, replay rows, U (including zero sentinel), original
        // role records, retained float/int metadata, shared tuple parameters,
        // and retained PER-RECORD neural activations (zero; cache uses U rows).
        dre_core::profile::phase_values("scorer_replay_shape",&[owners as f32,capacity as f32,(owner_tile*capacity) as f32,
            spans.unique_count as f32,(2*records) as f32,scalar_elements as f32,index_elements as f32,replay.parameter_elements() as f32,0.0]);
        let mut scores=Vec::new();let mut feedback=Vec::new();
        for first in (0..owners).step_by(owner_tile) {
            let last=(first+owner_tile).min(owners);let count=last-first;let n=count*capacity;
            let block=addresses.clone().slice([first*capacity..last*capacity,0..8]);
            let coordinate=|field:usize|block.clone().slice([0..n,field+4..field+5]).reshape([n]);
            let byte=|field:usize|pool.feature_bytes.clone().slice([first..last,0..capacity,field..field+1]).reshape([n]).float();
            let owner_ids=Tensor::<1,Int>::arange(first as i64..last as i64,&device).reshape([count,1]).expand([count,capacity]).reshape([n]);
            let base=source.first.clone().select(0,owner_ids.clone());let length=source.length.clone().select(0,owner_ids);
            let mut fields=Vec::with_capacity(8);
            for field in 0..4 {fields.push((coordinate(field).float()-base.clone())/length.clone());}
            for field in 0..4 {fields.push(byte(field));}
            let geometry=Tensor::stack(fields,1);
            let valid=possible.clone().slice([first..last]).reshape([n]);
            let (score,mixture)=replay.evaluate(&spans,first*capacity..last*capacity,block,geometry,
                logp.clone().slice([first..last]).reshape([n]),valid,capacity);
            scores.push(score.reshape([count,capacity]));feedback.push(mixture);
        }
        GpuPoolScores{scores:Tensor::cat(scores,0),valid:possible,feedback:Tensor::cat(feedback,0)}
    }
}
