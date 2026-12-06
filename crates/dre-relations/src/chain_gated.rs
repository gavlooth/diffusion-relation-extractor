//! One range-safe transition product per source group, then a log-sum over the
//! gated contributions. The forward and transposed layouts share their fixed
//! right-hand operands across all slots and query rows.
use burn::prelude::*;
use crate::{chain_kernels::log_sum_dim,chain_log_product::LogProductRight};

/// Elements of the [G, rows, S] partial product one call may form (256 MiB in FP32).
pub(crate) const GATED_ELEMENTS:usize=1<<26;

#[derive(Debug,Clone)]
pub(crate) struct GroupedTransition {
    forward:LogProductRight,
    transpose:LogProductRight,
    groups:usize,
    width:usize,
}

impl GroupedTransition {
    /// log W with the corresponding block maximum removed.
    pub fn new(log_weights:Tensor<2>,groups:usize)->Self {
        let states=log_weights.dims()[0];
        let width=states/groups;
        let forward=LogProductRight::new(log_weights.clone().reshape([groups,width,states]));
        // Collapse the transpose once, before any repeated products.
        let transpose=LogProductRight::new(log_weights.swap_dims(0,1).reshape([groups,width,states]));
        Self {forward,transpose,groups,width}
    }

    /// The log contributions by input group, [input group, row, output group, state].
    /// Carries the gates (including the removed block maxima) before the final reduction.
    pub fn contributions(&self, message:Tensor<2>, gates:Tensor<3>, transposed:bool)->Tensor<4> {
        let [rows,_states]=message.dims();
        let (groups,width)=(self.groups,self.width);
        let operand=if transposed {&self.transpose} else {&self.forward};
        let gates=if transposed {gates.swap_dims(1,2)} else {gates};
        let grouped=message.reshape([rows,groups,width]).swap_dims(0,1);
        operand.product(grouped).reshape([groups,rows,groups,width])
            +gates.swap_dims(0,1).reshape([groups,rows,groups,1])
    }

    pub fn product(&self,message:Tensor<2>,gates:Tensor<3>,transposed:bool)->Tensor<2> {
        let [rows,states]=message.dims();
        if rows==0 {return message;}
        let per=(GATED_ELEMENTS/(self.groups*states).max(1)).max(1);
        let one=|x:Tensor<2>,gates:Tensor<3>| {
            let count=x.dims()[0];
            log_sum_dim(self.contributions(x,gates,transposed),0).reshape([count,states])
        };
        if rows<=per {return one(message,gates);}
        Tensor::cat(message.split(per,0).into_iter().zip(gates.split(per,0))
            .map(|(x,gates)|one(x,gates)).collect(),0)
    }
}
