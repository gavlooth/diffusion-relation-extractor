//! Batched compensated sums over the immutable document/slot layout.
use super::{Bool,Device,Int,LogValue,Tensor,int};
use std::sync::Arc;

#[derive(Debug)]
pub(super) struct DocumentSumPlan {
    batch:usize,
    queries:usize,
    documents:usize,
    zero:bool,
    initial:Option<Tensor<1,Int>>,
    levels:Vec<SumLevel>,
}

#[derive(Debug)]
struct SumLevel {
    left:Tensor<1,Int>,
    right:Tensor<1,Int>,
    carry:Option<Tensor<1,Int>>,
    order:Option<Tensor<1,Int>>,
}

fn indices(values:Vec<usize>,device:&Device)->Tensor<1,Int> {
    let count=values.len();
    int(values.into_iter().map(|value|i32::try_from(value).expect("document sum index fits i32")).collect(),[count],device).inner()
}

fn permutation(values:Vec<usize>,length:usize,device:&Device)->Option<Tensor<1,Int>> {
    if values.len()==length&&values.iter().enumerate().all(|(index,&value)|index==value) {None}
    else {Some(indices(values,device))}
}

impl DocumentSumPlan {
    pub(super) fn new(query_documents:&[Arc<Vec<Option<usize>>>],queries:usize,documents:usize,device:&Device)->Self {
        let batch=query_documents.len();let owners=batch*queries;
        let mut groups=vec![Vec::new();batch*documents];
        for (row,slots) in query_documents.iter().enumerate() {
            assert_eq!(slots.len(),queries);
            for (query,&document) in slots.iter().enumerate() {if let Some(document)=document {
                assert!(document<documents);
                groups[row*documents+document].push(row*queries+query);
            }}
        }
        let zero=groups.iter().any(Vec::is_empty);
        let mut counts=Vec::with_capacity(groups.len());let mut first=Vec::new();
        for group in groups {
            if group.is_empty() {counts.push(1);first.push(owners);}
            else {counts.push(group.len());first.extend(group);}
        }
        let initial=permutation(first,owners+usize::from(zero),device);
        let mut levels=Vec::new();
        while counts.iter().any(|&count|count>1) {
            let pairs:usize=counts.iter().map(|count|count/2).sum();
            let mut left=Vec::with_capacity(pairs);let mut right=Vec::with_capacity(pairs);
            let mut carry=Vec::new();let mut order=Vec::new();let mut base=0;
            for count in &mut counts {
                let half=*count/2;let start=left.len();
                left.extend(base..base+half);right.extend(base+half..base+2*half);
                order.extend(start..start+half);
                if *count%2!=0 {order.push(pairs+carry.len());carry.push(base+*count-1);}
                base+=*count;*count=(*count).div_ceil(2);
            }
            let length=pairs+carry.len();
            levels.push(SumLevel {left:indices(left,device),right:indices(right,device),
                carry:if carry.is_empty(){None}else{Some(indices(carry,device))},order:permutation(order,length,device)});
        }
        Self {batch,queries,documents,zero,initial,levels}
    }

    pub(super) fn sum(&self,slots:LogValue<3>,missing:&Tensor<3,Bool>)->LogValue<3> {
        let [batch,queries,width]=slots.dims();assert_eq!([batch,queries],[self.batch,self.queries]);
        let device=slots.device();
        if batch==0 {return LogValue::from_tensor(Tensor::zeros([0,self.documents,width],&device));}
        let autodiff=device.is_autodiff();
        let index=|value:&Tensor<1,Int>|if autodiff{value.clone().autodiff()}else{value.clone()};
        let mut values=if queries==0 {LogValue::from_tensor(Tensor::zeros([1,width],&device))}else {
            slots.mask_fill(missing.clone().expand([batch,queries,width]),0.0).reshape([batch*queries,width])
        };
        if self.zero&&queries!=0 {values=LogValue::cat(vec![values,LogValue::from_tensor(Tensor::zeros([1,width],&device))],0);}
        if let Some(initial)=&self.initial {values=values.select(0,index(initial));}
        for level in &self.levels {
            // Each group pairs its first half with its second half, then keeps
            // an odd final value. This is the original per-document tree and
            // operand order, applied to every group in one tensor operation.
            let paired=values.clone().select(0,index(&level.left))+values.clone().select(0,index(&level.right));
            values=if let Some(carry)=&level.carry {LogValue::cat(vec![paired,values.select(0,index(carry))],0)}else{paired};
            if let Some(order)=&level.order {values=values.select(0,index(order));}
        }
        values.reshape([batch,self.documents,width])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn grouped_document_sum_preserves_residual_padding_and_gradients_cube_cpu() {
        fn two_sum(left:f32,right:f32)->(f32,f32) {
            let high=left+right;
            let low=if high.is_finite() {
                let virtual_right=high-left;
                (left-(high-virtual_right))+(right-virtual_right)
            }else{0.0};
            (high,low)
        }
        fn add(left:(f32,f32),right:(f32,f32))->(f32,f32) {
            let sum=two_sum(left.0,right.0);
            two_sum(sum.0,sum.1+(left.1+right.1))
        }
        let device=Device::cpu().autodiff();
        let documents=[Arc::new(vec![Some(0),Some(0),Some(0),Some(0),Some(1)]),
            Arc::new(vec![Some(0),Some(0),Some(0),None,None])];
        let high_values=vec![1e8,1e8,1.0,-1e8,-1e8,1.0,f32::NAN,f32::INFINITY,7.0,-2.0,
            1e8,4.0,-1e8,5.0,f32::NAN,f32::INFINITY,f32::INFINITY,f32::NAN,f32::NAN,f32::NAN];
        let low_values=vec![0.0f32,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,
            1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0];
        let missing_values=vec![false,false,false,true,false,false,false,true,true,true];
        let mut expected_high=Vec::new();let mut expected_low=Vec::new();
        for (row,slots) in documents.iter().enumerate() {for document in 0..2 {for field in 0..2 {
            // Independent scalar FP32 counterpart of the removed per-document
            // reduction: the first half pairs with the second half, with an odd
            // final value carried unchanged. Missing owners remain masked nodes.
            let mut values:Vec<_>=slots.iter().enumerate().filter(|(_,owner)|**owner==Some(document))
                .map(|(query,_)| {
                    let owner=row*5+query;
                    if missing_values[owner] {(0.0,0.0)}else{(high_values[owner*2+field],low_values[owner*2+field])}
                }).collect();
            while values.len()>1 {
                let pairs=values.len()/2;
                let mut next:Vec<_>=(0..pairs).map(|index|add(values[index],values[index+pairs])).collect();
                if values.len()%2!=0 {next.push(*values.last().unwrap());}
                values=next;
            }
            let (high,low)=values.first().copied().unwrap_or((0.0,0.0));
            expected_high.push(high);expected_low.push(low);
        }}}
        let plan=DocumentSumPlan::new(&documents,5,2,&device);
        let high=Tensor::from_data(TensorData::new(high_values,[2,5,2]),&device).require_grad();
        let low=Tensor::from_data(TensorData::new(low_values,[2,5,2]),&device).require_grad();
        let missing=super::super::boolean(missing_values,[2,5,1],&device);
        let pair=plan.sum(LogValue::new(high.clone(),low.clone()),&missing);
        assert_eq!(pair.high.to_data().try_to_vec_as::<f32>().unwrap(),expected_high);
        assert_eq!(pair.low.to_data().try_to_vec_as::<f32>().unwrap(),expected_low);
        let sum=pair.value();
        assert_eq!(sum.to_data().try_to_vec_as::<f32>().unwrap(),vec![1.0,1.0,7.25,-2.0,1.0,9.0,0.0,0.0]);
        let gradients=sum.sum().backward();
        let mut expected=vec![1.0;6];expected.extend([0.0;2]);expected.extend([1.0;6]);expected.extend([0.0;6]);
        assert_eq!(high.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),expected);
        assert_eq!(low.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),expected);
    }
}
