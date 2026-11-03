//! Attached, document-reset source pooling shared by public evidence and replay.
use super::*;
use burn::tensor::IntDType;

#[derive(Debug,Clone)]
pub(super) struct SourcePrefix {
    prefix:Tensor<2>,first:Tensor<1,Int>,last:Tensor<1,Int>,tokens:usize,batch:usize,
}
impl SourcePrefix {
    pub(super) fn new(source:Tensor<3>,ranges:impl IntoIterator<Item=impl AsRef<[(usize,usize)]>>)->Self {
        let [batch,tokens,hidden]=source.dims();let device=source.device();
        let mut rows=Vec::with_capacity(batch);let mut first=vec![-1i64;batch*tokens];let mut last=first.clone();
        for (row,documents) in ranges.into_iter().enumerate(){
            let mut pieces=vec![Tensor::zeros([1,1,hidden],&device)];let mut end=0;
            for &(lo,hi) in documents.as_ref() {
                if end<lo{pieces.push(Tensor::zeros([1,lo-end,hidden],&device));}
                pieces.push(source.clone().slice([row..row+1,lo..hi+1]).cumsum(1));end=hi+1;
                for token in lo..=hi{first[row*tokens+token]=lo as i64;last[row*tokens+token]=hi as i64;}
            }
            if end<tokens{pieces.push(Tensor::zeros([1,tokens-end,hidden],&device));}
            rows.push(Tensor::cat(pieces,1));
        }
        Self{prefix:Tensor::cat(rows,0).reshape([batch*(tokens+1),hidden]),
            first:Tensor::from_data(TensorData::new(first,[batch*tokens]),(&device,burn::tensor::DType::I64)),
            last:Tensor::from_data(TensorData::new(last,[batch*tokens]),(&device,burn::tensor::DType::I64)),tokens,batch}
    }
    /// Half-open ranges; callers have already checked document ownership.
    fn mean(&self,rows:Tensor<1,Int>,lo:Tensor<1,Int>,hi:Tensor<1,Int>,first:Tensor<1,Int>)->Tensor<2>{
        let n=rows.dims()[0];let base=rows*(self.tokens+1) as i64;
        let upper=self.prefix.clone().select(0,base.clone()+hi.clone());
        let lower=self.prefix.clone().select(0,base+lo.clone()).mask_fill(lo.clone().equal(first).reshape([n,1]),0.0);
        let empty=hi.clone().lower_equal(lo.clone()).reshape([n,1]);
        ((upper-lower)/(hi-lo).clamp_min(1).float().reshape([n,1])).mask_fill(empty,0.0)
    }
    pub(super) fn valid_spans(&self,rows:Tensor<1,Int>,starts:Tensor<1,Int>,ends:Tensor<1,Int>)->Tensor<1,Bool>{
        let safe_rows=rows.clone().clamp(0,self.batch as i64-1);let safe_start=starts.clone().clamp(0,self.tokens as i64-1);
        let base=safe_rows*self.tokens as i64;
        let first=self.first.clone().select(0,base.clone()+safe_start.clone());
        let last=self.last.clone().select(0,base+safe_start);
        rows.clone().greater_equal_elem(0).bool_and(rows.lower_elem(self.batch as i64))
            .bool_and(starts.clone().greater_equal_elem(0)).bool_and(starts.clone().lower_elem(self.tokens as i64))
            .bool_and(first.greater_equal_elem(0)).bool_and(ends.clone().greater_equal(starts)).bool_and(ends.lower_equal(last))
    }
    pub(super) fn span_means(&self,rows:Tensor<1,Int>,starts:Tensor<1,Int>,ends:Tensor<1,Int>)->Tensor<2>{
        let first=self.first.clone().select(0,rows.clone()*self.tokens as i64+starts.clone());
        self.mean(rows,starts,ends+1,first)
    }
    /// Inclusive mention endpoints; physical order, independent of subject role.
    pub(super) fn summaries(&self,addresses:&Tensor<2,Int>,valid:Tensor<1,Bool>,no_relation:usize)->Tensor<2>{
        let n=addresses.dims()[0];let field=|i|addresses.clone().slice([0..n,i..i+1]).reshape([n]).cast(IntDType::I64);
        let rows=field(0);let ss=field(4);let se=field(5);let os=field(6);let oe=field(7);
        let safe_rows=rows.clone().clamp(0,self.batch as i64-1);let safe_start=ss.clone().clamp(0,self.tokens as i64-1);
        let first=self.first.clone().select(0,safe_rows.clone()*self.tokens as i64+safe_start.clone());
        let last=self.last.clone().select(0,safe_rows.clone()*self.tokens as i64+safe_start);
        let valid=valid.bool_and(field(3).not_equal_elem(no_relation as i64)).bool_and(field(3).greater_equal_elem(0))
            .bool_and(self.valid_spans(rows.clone(),ss.clone(),se.clone()))
            .bool_and(self.valid_spans(rows,os.clone(),oe.clone()))
            .bool_and(os.clone().greater_equal(first.clone())).bool_and(oe.clone().lower_equal(last.clone()));
        let missing=valid.bool_not();let safe=|x:Tensor<1,Int>|x.mask_fill(missing.clone(),0);
        let rows=safe(safe_rows);let first=safe(first);let last=safe(last);
        let left=ss.clone().min_pair(os.clone());let right=se.clone().max_pair(oe.clone())+1;
        let gap_lo=se.min_pair(oe)+1;let gap_hi=ss.max_pair(os);
        let radius=dre_attention::LOCAL_ATTENTION_RADIUS as i64;
        let left=safe(left);let right=safe(right);
        let a=self.mean(rows.clone(),(left.clone()-radius).max_pair(first.clone()),left,first.clone());
        let b=self.mean(rows.clone(),safe(gap_lo),safe(gap_hi),first.clone());
        let c=self.mean(rows,right.clone(),(right+radius).min_pair(last+1),first);
        Tensor::cat(vec![a,b,c],1).mask_fill(missing.reshape([n,1]),0.0)
    }
}

#[derive(Debug)]
pub(super) struct PairProjection {pub(super) values:Tensor<2>,pub(super) ids:Tensor<1,Int>,pub(super) unique_count:usize}
/// Group compact canonical span IDs, never a global-token fourth-power key.
pub(super) fn project_pairs(source:&SourcePrefix,projection:&Tensor<2>,addresses:&Tensor<2,Int>,valid:&Tensor<1,Bool>,span_ids:&Tensor<2,Int>,span_count:usize,no_relation:usize)->PairProjection{
    let n=addresses.dims()[0];let device=addresses.device();
    let a=span_ids.clone().slice([0..n,0..1]).reshape([n]).cast(IntDType::I64);
    let b=span_ids.clone().slice([0..n,1..2]).reshape([n]).cast(IntDType::I64);
    let positive=valid.clone().bool_and(a.clone().greater_elem(0)).bool_and(b.clone().greater_elem(0));
    let keys=(a.clone().min_pair(b.clone())*span_count as i64+a.max_pair(b)).mask_fill(positive.bool_not(),0);
    let keys=Tensor::cat(vec![keys,Tensor::<1,Int>::zeros([1],&device).cast(IntDType::I64)],0);let total=n+1;
    let (sorted,permutation)=keys.sort_with_indices(0);
    let flags=Tensor::cat(vec![Tensor::<1,Int>::ones([1],&device).cast(IntDType::I32),
        sorted.clone().slice([1..total]).not_equal(sorted.clone().slice([0..total-1])).int().cast(IntDType::I32)],0);
    let groups=crate::gpu_metadata::inclusive_scan(flags.clone())-1;
    let count=groups.clone().max()+1;
    let unique_count=dre_core::profile::host_readback("source_pair_unique_count",||count.to_data().try_to_vec_as::<i64>()).expect("GPU source-pair unique count")[0] as usize;
    let first=crate::gpu_metadata::masked_unique_scatter(groups.clone(),Tensor::<1,Int>::arange(0..total as i64,&device).cast(IntDType::I32),flags.greater_elem(0),unique_count,0);
    let representatives=permutation.clone().select(0,first).clamp_max(n.saturating_sub(1) as i64);
    let inverse=crate::gpu_metadata::unique_int_scatter(permutation.cast(IntDType::I32),groups,total,0);
    let unique=source.summaries(&addresses.clone().select(0,representatives.clone()),valid.clone().select(0,representatives),no_relation);
    let missing=Tensor::<1,Int>::arange(0..unique_count as i64,&device).equal_elem(0).reshape([unique_count,1]);
    let values=unique.mask_fill(missing.clone(),0.0).matmul(projection.clone()).mask_fill(missing,0.0);
    PairProjection{values,ids:inverse.slice([0..n]),unique_count}
}

#[cfg(test)]
#[path="pair_context_tests.rs"]
mod tests;
