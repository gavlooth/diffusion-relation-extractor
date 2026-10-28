//! Jointly learned choice among top-eight source boundaries and an explicit NONE option.
//!
//! Source projections are shared across options and refinement rounds. Ordinary scoring retains
//! its per-round padded execution. Post-rollout span training packs only known roles across
//! retained rounds, replaying both original padded dropout draws (including unused predictions).
//! Shared attention linears fold role/option axes into one GEMM. With 128 roles their operands
//! are `[8320,512] @ [512,512]`, not broadcast `[128,65,512] @ [1,512,512]`.
//! Training omits unused decoding; inference retains the complete span readout.
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, softmax};
use crate::learned_output::{LearnedOutputDropout,LearnedOutputMlp, LEARNED_OUTPUT_WIDTH, probability_entropy, zero_loss};
use crate::plan::{boolean, float, int, raw_covers_to_tokens,source_union_missing};
use crate::pointer::{debug_assert_index_bounds, PointerEndpoint, PointerHead, PointerState, PointerStepOutput, SourcePointerContext, SourceToken};
use crate::commitment::{CommitState,ENDPOINT_STATISTICS,COMMIT_STATISTICS};

pub const BOUNDARY_RANKS: usize = 8;
pub const BOUNDARY_OPTIONS: usize = 65;
pub const BOUNDARY_NONE: usize = 64;
const TILE: usize = 128;
const WIDTH_FEATURES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryRole { Subject, Object }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundaryOwner { pub row: usize, pub query: usize, pub role: BoundaryRole, pub document: usize }

#[derive(Debug,Clone)]
struct FixedBoundary { span:Option<(usize,usize)>, tokens:[usize;2], byte_offsets:[i32;2] }

#[derive(Clone,Copy)]
enum BoundaryObservations<'a> {
    Device,Unobserved,Supplied(&'a [[Option<PointerEndpoint>;4]]),
}

#[derive(Config, Debug)]
pub struct BoundaryPairScorerConfig { pub hidden: usize }
impl BoundaryPairScorerConfig {
    pub fn init(&self, device: &Device) -> BoundaryPairScorer { BoundaryPairScorer::new(self.hidden, device) }
}

#[derive(Module, Debug)]
pub struct BoundaryPairScorer {
    pub mlp: LearnedOutputMlp,
    pub width_embedding: Embedding,
    pub attention_query: Linear,
    pub attention_key: Linear,
    pub attention_value: Linear,
    pub attention_output: Linear,
    pub attention_norm: LayerNorm,
    pub score_projection: Linear,
}

/// Invariant first-layer source, strict-interior and width features for one source batch.
/// Tensor clones share their differentiable graph across all consuming refinement rounds.
#[derive(Debug,Clone)]
pub struct BoundarySourceProjection {
    start:Tensor<2>,end:Tensor<2>,interior:Tensor<3>,width:Tensor<2>,
    scalar_weight:Tensor<2>,bias:Option<Tensor<2>>,
}
impl BoundarySourceProjection {
    fn without_grad(&self)->Self {
        let detach=|value:&Tensor<2>|value.clone().inner().autodiff();
        Self {start:detach(&self.start),end:detach(&self.end),interior:self.interior.clone().inner().autodiff(),
            width:detach(&self.width),scalar_weight:detach(&self.scalar_weight),bias:self.bias.as_ref().map(detach)}
    }
}

/// Query projections remain specific to each round; nonlinear option tensors are unchanged.
#[derive(Debug,Clone)]
struct BoundaryFirstProjection {
    query:Tensor<2>,source:BoundarySourceProjection,interior:Tensor<2>,
}
impl BoundaryFirstProjection {
    fn without_grad(&self)->Self {
        Self {query:self.query.clone().inner().autodiff(),source:self.source.without_grad(),interior:self.interior.clone().inner().autodiff()}
    }

    fn options(&self,queries:Tensor<2>,source_indices:Tensor<2,Int>,interior_indices:Tensor<2,Int>,
        widths:Tensor<2>,buckets:Tensor<2,Int>,scalars:Tensor<2>)->Tensor<2> {
        let roles=queries.dims()[0];let count=roles*BOUNDARY_OPTIONS;let width=LEARNED_OUTPUT_WIDTH;
        debug_assert_eq!(queries.dims(),[roles,width]);
        debug_assert_eq!(source_indices.dims(),[count,2]);
        debug_assert_eq!(interior_indices.dims(),[count,2]);
        debug_assert_eq!(widths.dims(),[count,1]);
        debug_assert_eq!(buckets.dims(),[count,1]);
        debug_assert_eq!(scalars.dims(),[count,5]);
        let column=|indices:Tensor<2,Int>,side|indices.slice([0..count,side..side+1]).reshape([count]);
        let interior=(self.interior.clone().select(0,column(interior_indices.clone(),1))
            -self.interior.clone().select(0,column(interior_indices,0)))/widths;
        let first=queries.unsqueeze_dim::<3>(1).expand([roles,65,width]).reshape([count,width])
            +self.source.start.clone().select(0,column(source_indices.clone(),0))
            +self.source.end.clone().select(0,column(source_indices,1))
            +interior+self.source.width.clone().select(0,buckets.reshape([count]))
            +scalars.matmul(self.source.scalar_weight.clone());
        match &self.source.bias {Some(bias)=>first+bias.clone(),None=>first}
    }
}

/// Host entries describe only real query roles, ordered row/query/subject/object.
/// The tensor handles retain encoder/query gradients; no feature readback is used.
#[derive(Debug, Clone)]
pub struct BoundaryCandidates {
    pub owners: Vec<BoundaryOwner>,
    /// Compact scored-role index to full owner index. Observed roles have no candidate rows.
    pub scored_roles:Vec<usize>,
    /// Candidate metadata is `[S,65]`, not `[N,65]`.
    pub spans: Vec<[Option<(usize, usize)>; BOUNDARY_OPTIONS]>,
    tokens: Vec<[[usize;2]; BOUNDARY_OPTIONS]>,
    pub valid: Vec<[bool; BOUNDARY_OPTIONS]>,
    /// Circuit readouts for free endpoints and hard points for supplied/committed endpoints.
    pub token_probabilities: [Tensor<3>; 4],
    /// External observation flags only; model-committed roles remain scored.
    pub field_observed: Tensor<3>,
    /// Endpoint writing-call entropies, without a retained relation distribution.
    pub committed_token_entropies: Option<(Tensor<3, Bool>, Tensor<3>)>,
    query: Tensor<2>,
    /// Raw source storage is shared with the context; candidate preparation makes no source copies.
    source: Tensor<2>,
    /// Only candidate endpoints enter the reusable source projection; pooled output spans use `source`.
    source_projection_missing:Tensor<2,Bool>,
    interior_projection_missing:Tensor<3,Bool>,
    source_tokens: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<SourceToken>>>>>,
    document_ranges: std::sync::Arc<Vec<std::sync::Arc<Vec<(usize,usize)>>>>,
    tokens_per_row: usize,
    source_indices: Tensor<2, Int>,
    interior_indices: Tensor<2, Int>,
    widths: Tensor<2>,
    width_buckets: Tensor<1, Int>,
    token_logp: Tensor<2>,
    byte_probability: Tensor<2>,
    byte_entropies: Tensor<2>,
    #[cfg(test)]
    token_indices: Tensor<2, Int>,
    byte_offsets: Tensor<2, Int>,
    fixed: Vec<Option<FixedBoundary>>,
    commit_snapshot:Option<std::sync::Arc<BoundaryCommitSnapshot>>,
}

#[derive(Debug, Clone)]
pub struct BoundaryPairOutput {
    /// Only predicted roles have 65-way distributions and option indices: `[S,65]`, `[S]`.
    pub logits: Tensor<2>,
    pub probabilities: Tensor<2>,
    pub selected_indices: Tensor<1, Int>,
    /// Chosen intervals and selected features are restored to full owner order `[N,...]`.
    pub chosen: Vec<Option<(usize, usize)>>,
    /// Exact circuit endpoint values of the selected options, including supplied values and NONE.
    pub chosen_tokens: Vec<[usize;2]>,
    pub selected_span_features: Tensor<2>,
    pub selected_byte_probability: Tensor<2>,
    pub selected_probability: Tensor<1>,
    pub selected_byte_entropies: Tensor<2>,
    pub selected_byte_offsets: Tensor<2, Int>,
    pub none_probability: Tensor<1>,
    pub entropies: Tensor<1>,
}

/// The exact host commitment values already downloaded during candidate preparation.
#[derive(Debug,Clone)]
pub struct BoundaryCommitSnapshot {
    pub known:Vec<i32>,pub values:Vec<i32>,pub bytes:Vec<i32>,pub statistics:Vec<f32>,
}

/// Apply one shared row-wise linear as a single matrix product, then restore the row axes.
/// In particular `[128,65,512]` must not become 128 separate 65-row products.
pub fn row_linear<const D:usize>(layer:&Linear,input:Tensor<D>)->Tensor<D> {
    let mut shape=input.dims();let width=shape[D-1];let rows=shape[..D-1].iter().product::<usize>();
    let weight=layer.weight.val();let bias=layer.bias.as_ref().map(|bias|bias.val());
    let output=burn::tensor::module::linear(input.reshape([rows,width]),weight,None);
    shape[D-1]=output.dims()[1];let output=output.reshape(shape);
    // Keep bias broadcasting on the original axes, including its backward reduction order.
    match bias {Some(bias)=>output+bias.unsqueeze(),None=>output}
}

#[track_caller]
fn host_int<const D: usize>(value: &Tensor<D, Int>) -> Vec<i32> {
    dre_core::profile::host_readback("boundary_pair_host_int", || value.to_data().try_to_vec_as::<i32>().expect("integer tensor"))
}
#[track_caller]
fn host_float<const D: usize>(value: &Tensor<D>) -> Vec<f32> {
    dre_core::profile::host_readback("boundary_pair_host_float", || value.to_data().try_to_vec_as::<f32>().expect("float tensor"))
}

/// Finite feature for zero or absent candidates; positive probabilities keep their exact logarithm.
fn log_probability_feature(probability:Tensor<2>,zero_or_absent:Tensor<2,Bool>)->Tensor<2> {
    probability.mask_fill(zero_or_absent.clone(),1.0).log()
        .mask_fill(zero_or_absent,(1e-30f32).ln())
}

fn attention_outside_mask(outside:Tensor<2,Bool>)->Tensor<4,Bool> {
    let rows=outside.dims()[0];
    debug_assert_eq!(outside.dims()[1],65);
    let shape=[rows,4,65,65];
    // Flattening the expanded head/query axes forces dense storage, as in relay attention.
    outside.reshape([rows,1,1,65]).expand(shape)
        .reshape([rows*4*65*65]).reshape(shape)
}

fn source_prefix(source:Tensor<3>)->Tensor<2> {
    let [b,t,h]=source.dims();let device=source.device();
    Tensor::cat(vec![Tensor::zeros([b,1,h],&device),source.cumsum(1)],1).reshape([b*(t+1),h])
}

impl BoundaryCandidates {
    pub fn commit_snapshot(&self)->Option<&std::sync::Arc<BoundaryCommitSnapshot>> {self.commit_snapshot.as_ref()}

    fn source_with_dummy(&self)->Tensor<2> {
        let h=self.source.dims()[1];
        Tensor::cat(vec![self.source.clone(),Tensor::zeros([1,h],&self.source.device())],0)
    }

    fn interior_source(&self)->Tensor<3> {
        let [_,h]=self.source.dims();
        self.source.clone().reshape([self.source_tokens.len(),self.tokens_per_row,h])
            .mask_fill(self.interior_projection_missing.clone(),0.0)
    }

    /// Observed roles are source facts, not a learned span-versus-NONE decision.
    pub fn fixed(context:&SourcePointerContext,state:&PointerState,step:&PointerStepOutput)->Self {
        Self::prepare(None,context,state,step,None,None,BoundaryObservations::Device)
    }

    /// Use the validated host observations without downloading their unchanged tensor copies.
    pub fn fixed_with_observations(context:&SourcePointerContext,state:&PointerState,step:&PointerStepOutput,
        observations:&[[Option<PointerEndpoint>;4]])->Self {
        Self::prepare(None,context,state,step,None,None,BoundaryObservations::Supplied(observations))
    }

    /// No candidate generation or score-network forward is involved for an entirely observed batch.
    pub fn fixed_output(&self)->BoundaryPairOutput {
        assert!(self.scored_roles.is_empty(),"predicted roles require learned candidate scores");
        self.output(Tensor::empty([0,65],&self.source.device()))
    }

    fn output(&self,logits:Tensor<2>)->BoundaryPairOutput {
        use burn::tensor::IndexingUpdateOp;
        let n=self.owners.len();let scored=self.scored_roles.len();let h=self.source.dims()[1];let device=self.source.device();
        assert_eq!(logits.dims(),[scored,65]);
        let probabilities=if scored==0 {Tensor::empty([0,65],&device)} else {softmax(logits.clone(),1)};
        let selected_indices=if scored==0 {Tensor::empty([0],&device)} else {logits.clone().argmax(1).reshape([scored])};
        let selected=if scored==0 {Vec::new()} else {host_int(&selected_indices)};
        debug_assert_index_bounds(&selected,65,"boundary selected option gather");
        debug_assert!(self.scored_roles.iter().all(|&full|full < n && full <= i32::MAX as usize),
            "boundary scored-role restoration must address full owners");
        let mut chosen:Vec<_>=self.fixed.iter().map(|fixed|fixed.as_ref().and_then(|fixed|fixed.span)).collect();
        let mut chosen_tokens:Vec<_>=self.fixed.iter().map(|fixed|fixed.as_ref().map_or([self.tokens_per_row;2],|fixed|fixed.tokens)).collect();
        for (row,&full) in self.scored_roles.iter().enumerate() {
            chosen[full]=self.spans[row][selected[row] as usize];
            chosen_tokens[full]=self.tokens[row][selected[row] as usize];
        }
        let mut selected_probability=Tensor::ones([n],&device);
        let mut none_probability=float(self.fixed.iter().map(|fixed|if fixed.as_ref().is_some_and(|fixed|fixed.span.is_none()) {1.0}else{0.0}).collect(),[n],&device);
        let mut entropies=Tensor::zeros([n],&device);
        let mut selected_byte_probability=Tensor::ones([n,2],&device);
        let mut selected_byte_entropies=Tensor::zeros([n,2],&device);
        let mut selected_byte_offsets=int(self.fixed.iter().flat_map(|fixed|fixed.as_ref().map_or([0;2],|fixed|fixed.byte_offsets)).collect(),[n,2],&device);
        if scored>0 {
            let indices=int(self.scored_roles.iter().map(|&index|index as i32).collect(),[scored],&device);
            let gather=|value:Tensor<2>|value.reshape([scored,65,2])
                .gather(1,selected_indices.clone().reshape([scored,1,1]).expand([scored,1,2])).reshape([scored,2]);
            let bytes=self.byte_offsets.clone().reshape([scored,65,2])
                .gather(1,selected_indices.clone().reshape([scored,1,1]).expand([scored,1,2])).reshape([scored,2]);
            selected_probability=selected_probability.select_assign(0,indices.clone(),
                probabilities.clone().gather(1,selected_indices.clone().reshape([scored,1])).reshape([scored]),IndexingUpdateOp::Assign);
            none_probability=none_probability.select_assign(0,indices.clone(),probabilities.clone().slice([0..scored,64..65]).reshape([scored]),IndexingUpdateOp::Assign);
            entropies=entropies.select_assign(0,indices.clone(),probability_entropy(probabilities.clone()),IndexingUpdateOp::Assign);
            // Keep the original feature graph, independent of which score rows require gradients.
            selected_byte_probability=selected_byte_probability.select_assign(0,indices.clone(),gather(self.byte_probability.clone()),IndexingUpdateOp::Assign);
            selected_byte_entropies=selected_byte_entropies.select_assign(0,indices.clone(),gather(self.byte_entropies.clone()),IndexingUpdateOp::Assign);
            selected_byte_offsets=selected_byte_offsets.select_assign(0,indices,bytes,IndexingUpdateOp::Assign);
        }
        let selected_span_features=if n==0 {Tensor::empty([0,h],&device)} else {
            let execution=n.next_power_of_two();let mut first=Vec::with_capacity(execution);
            let mut last=Vec::with_capacity(execution);let mut widths=Vec::with_capacity(execution);
            let mut ranges=Vec::with_capacity(n);
            for (owner,span) in self.owners.iter().zip(&chosen) {
                let covered=span.and_then(|(start,end)| {
                    let (first,last)=self.document_ranges[owner.row][owner.document];
                    let covers=self.source_tokens[owner.row][first..=last].iter()
                        .map(|token|{let token=token.as_ref().expect("document source token");(token.start,token.end)});
                    raw_covers_to_tokens(covers,start,end).map(|tokens| {
                        let local_first=first+tokens.start;let local_last=first+tokens.end;
                        ranges.push((owner.row,local_first,local_last));
                        let base=owner.row*(self.tokens_per_row+1);(base+local_first,base+local_last,tokens.len())
                    })
                });
                let (start,end,width)=covered.unwrap_or((0,0,1));
                first.push(start as i32);last.push(end as i32);widths.push(width as f32);
            }
            first.resize(execution,0);last.resize(execution,0);widths.resize(execution,1.0);
            let b=self.source_tokens.len();let t=self.tokens_per_row;
            debug_assert_index_bounds(&first,b*(t+1),"boundary selected-cover prefix starts");
            debug_assert_index_bounds(&last,b*(t+1),"boundary selected-cover prefix ends");
            debug_assert!(ranges.iter().all(|&(row,start,end)|row < b && start <= end && end <= t),
                "boundary selected-cover source ranges");
            let source=self.source.clone().slice([0..b*t,0..h]).reshape([b,t,h])
                .mask_fill(source_union_missing(b,t,ranges,&device),0.0);
            let prefix=Tensor::cat(vec![Tensor::zeros([b,1,h],&device),source.cumsum(1)],1).reshape([b*(t+1),h]);
            ((prefix.clone().select(0,int(last,[execution],&device))-prefix.select(0,int(first,[execution],&device)))
                /float(widths,[execution,1],&device)).slice([0..n,0..h])
        };
        BoundaryPairOutput {logits,probabilities,selected_indices,chosen,chosen_tokens,selected_span_features,selected_byte_probability,
            selected_probability,selected_byte_entropies,selected_byte_offsets,none_probability,entropies}
    }

    fn prepare(head:Option<&PointerHead>,context:&SourcePointerContext,state:&PointerState,step:&PointerStepOutput,
        token_log_marginals:Option<&[Tensor<3>;4]>,commit:Option<&CommitState>,observations:BoundaryObservations<'_>)->Self {
        use burn::tensor::IndexingUpdateOp;
        let [b,q,h]=step.hidden.dims();let t=context.none;let width=t+1;let device=step.hidden.device();
        assert_eq!(context.h_final.dims(),[b,t,h]);assert_eq!(state.observed.dims(),[b,q,4]);
        debug_assert_eq!(context.values.dims(),[b,width,h]);
        debug_assert_eq!(context.byte_outside.dims(),[b,width,context.byte_classes]);
        debug_assert_eq!(context.slot_documents.len(),b);
        debug_assert!(context.slot_documents.iter().all(|row|row.len()==q));
        for field in 0..4 {
            debug_assert_eq!(state.token[field].dims(),[b,q,width]);
            debug_assert_eq!(step.pointers.token[field].dims(),[b,q,width]);
            debug_assert_eq!(step.pointers.byte_queries[field].dims(),[b,q,h]);
        }
        let count=context.slot_documents.iter().map(|row|row.iter().filter(|doc|doc.is_some()).count()).sum::<usize>()*2;
        let mut owners=Vec::with_capacity(count);
        for row in 0..b {for query in 0..q {
            if let Some(document)=context.slot_documents[row][query] {
                for role in [BoundaryRole::Subject,BoundaryRole::Object] {owners.push(BoundaryOwner{row,query,role,document});}
            }
        }}
        if let BoundaryObservations::Supplied(observations)=observations {
            assert_eq!(observations.len(),b*q,"one host observation per query");
        }
        let downloaded_observed=if count>0&&matches!(observations,BoundaryObservations::Device) {
            host_float(&state.observed)
        }else{Vec::new()};
        let observed=|flat:usize,field:usize|match observations {
            BoundaryObservations::Device=>downloaded_observed[flat*4+field],
            BoundaryObservations::Unobserved=>0.0,
            BoundaryObservations::Supplied(observations)=>f32::from(observations[flat][field].is_some()),
        };
        // A completely supplied batch must retain its zero-candidate, zero-score bypass.
        let commit=commit.filter(|_|owners.iter().any(|owner| {
            let field=if owner.role==BoundaryRole::Subject {0}else{2};
            let flat=owner.row*q+owner.query;
            observed(flat,field)<0.5||observed(flat,field+1)<0.5
        }));
        let commit_snapshot=commit.map(|answer| {
            let integers=host_int(&Tensor::cat(vec![answer.known.clone().int().reshape([b*q*5]),
                answer.values.clone().reshape([b*q*5]),answer.bytes.clone().reshape([b*q*4])],0));
            std::sync::Arc::new(BoundaryCommitSnapshot {
                known:integers[..b*q*5].to_vec(),values:integers[b*q*5..b*q*10].to_vec(),
                bytes:integers[b*q*10..].to_vec(),statistics:host_float(&answer.statistics),
            })
        });
        let committed_known=commit_snapshot.as_ref().map(|snapshot|&snapshot.known);
        let committed_values=commit_snapshot.as_ref().map(|snapshot|&snapshot.values);
        let committed_bytes=commit_snapshot.as_ref().map(|snapshot|&snapshot.bytes);
        let committed_stats=commit_snapshot.as_ref().map(|snapshot|&snapshot.statistics);
        let committed_endpoint=|owner:&BoundaryOwner,field:usize|committed_known.as_ref().is_some_and(|known|
            known[(owner.row*q+owner.query)*5+field+1]!=0);
        let committed_role=|owner:&BoundaryOwner| {
            let field=if owner.role==BoundaryRole::Subject {0}else{2};
            committed_endpoint(owner,field)&&committed_endpoint(owner,field+1)
        };
        let fixed_data=if count==0||!matches!(observations,BoundaryObservations::Device)||!downloaded_observed.iter().any(|&flag|flag>0.5) {Vec::new()} else {
            let mut parts:Vec<_>=state.token.iter().map(|value|value.clone().mask_fill(context.outside.clone(),0.0)
                .mask_fill(context.query_missing.clone(),0.0).argmax(2).reshape([b*q])).collect();
            parts.push(state.observed_offsets.clone().reshape([b*q*4]));
            host_int(&Tensor::cat(parts,0))
        };
        let endpoint=|owner:&BoundaryOwner,field:usize| {
            if let BoundaryObservations::Supplied(observations)=observations {
                return observations[owner.row*q+owner.query][field].expect("observed boundary endpoint");
            }
            let token=fixed_data[field*b*q+owner.row*q+owner.query];
            let offset=fixed_data[4*b*q+(owner.row*q+owner.query)*4+field];
            debug_assert!(token >= 0 && token as usize <= t,"boundary observed token {token} outside T+1={width}");
            debug_assert!(offset >= 0 && (offset as usize) < context.byte_classes,
                "boundary observed byte {offset} outside L={}",context.byte_classes);
            debug_assert!(token as usize != t || offset == 0,"observed NONE has only byte zero");
            PointerEndpoint {token:token as usize,byte_offset:offset as usize}
        };
        let field_of=|role:BoundaryRole|if role==BoundaryRole::Subject {0} else {2};
        let mut fixed=Vec::with_capacity(count);let mut scored_roles=Vec::with_capacity(count);
        for (index,owner) in owners.iter().enumerate() {
            let field=field_of(owner.role);let flat=owner.row*q+owner.query;
            if observed(flat,field)>0.5 && observed(flat,field+1)>0.5 {
                let start=endpoint(owner,field);let end=endpoint(owner,field+1);
                let span=context.raw_offset(owner.row,start).zip(context.raw_offset(owner.row,end))
                    .filter(|&(a,z)|a<z);
                fixed.push(Some(FixedBoundary{span,tokens:[start.token,end.token],byte_offsets:[start.byte_offset as i32,end.byte_offset as i32]}));
            } else {scored_roles.push(index);fixed.push(None);}
        }
        if head.is_none() {assert!(scored_roles.is_empty(),"fixed boundary preparation requires observed spans");}
        let scored=scored_roles.len();
        let mut result=Self {
            owners,scored_roles,fixed,spans:Vec::with_capacity(scored),tokens:Vec::with_capacity(scored),valid:Vec::with_capacity(scored),
            token_probabilities:std::array::from_fn(|field|state.token[field].clone()
                .mask_fill(context.outside.clone(),0.0).mask_fill(context.query_missing.clone(),0.0)),
            field_observed:state.observed.clone(),
            committed_token_entropies:commit.map(|answer| {
                let known=answer.known.clone().slice([0..b,0..q,1..5]);
                let entropy=Tensor::cat((0..4).map(|field|answer.statistics.clone()
                    .slice([0..b,0..q,2+field*ENDPOINT_STATISTICS..3+field*ENDPOINT_STATISTICS])).collect(),2);
                (known,entropy)
            }),
            query:Tensor::empty([0,h],&device),source:context.h_final.clone().reshape([b*t,h]),
            interior_projection_missing:Tensor::empty([0,0,1],&device),
            source_projection_missing:Tensor::empty([0,1],&device),
            source_tokens:context.token_offsets.clone(),document_ranges:context.document_ranges.clone(),tokens_per_row:t,
            source_indices:Tensor::empty([0,2],&device),interior_indices:Tensor::empty([0,2],&device),
            widths:Tensor::empty([0,1],&device),width_buckets:Tensor::empty([0],&device),
            token_logp:Tensor::empty([0,2],&device),byte_probability:Tensor::empty([0,2],&device),
            byte_entropies:Tensor::empty([0,2],&device),byte_offsets:Tensor::empty([0,2],&device),commit_snapshot:commit_snapshot.clone(),
            #[cfg(test)]
            token_indices:Tensor::empty([0,2],&device),
        };
        if scored==0 {return result;}
        let token_log_marginals=token_log_marginals.expect("predicted roles require circuit conditional marginals");
        for field in token_log_marginals {assert_eq!(field.dims(),[b,q,width]);}
        // Endpoint bytes can enclose only an uncovered gap; such a span has no source representation.
        let coverage:Vec<_>=context.token_offsets.iter().map(|tokens|{
            let mut documents=std::collections::BTreeMap::<usize,Vec<(usize,usize)>>::new();
            for token in tokens.iter().flatten().filter(|token|token.start<token.end) {
                documents.entry(token.document).or_default().push((token.start,token.end));
            }
            for spans in documents.values_mut() {
                spans.sort_unstable();
                let mut count=0;
                for index in 0..spans.len() {
                    let span=spans[index];
                    if count>0&&span.0<=spans[count-1].1 {spans[count-1].1=spans[count-1].1.max(span.1);}
                    else {spans[count]=span;count+=1;}
                }
                spans.truncate(count);
            }
            documents
        }).collect();
        let overlaps_source=|owner:&BoundaryOwner,(start,end):(usize,usize)|{
            coverage[owner.row].get(&owner.document).is_some_and(|spans|{
                let next=spans.partition_point(|&(_,covered_end)|covered_end<=start);
                spans.get(next).is_some_and(|&(covered_start,_)|covered_start<end)
            })
        };
        assert!(t>0,"predicted spans require source tokens");
        let head=head.expect("unobserved roles require conditional byte heads");
        let endpoints=scored*2;let ranks=endpoints*8;let log_zero=(1e-30f32).ln();
        let mut tokens=vec![t;ranks];let mut offsets=vec![0usize;ranks];let mut legal=vec![false;ranks];
        let mut initial_logs=vec![log_zero;ranks];let mut initial_none=vec![log_zero;endpoints];
        for (role,&full) in result.scored_roles.iter().enumerate() {
            let owner=&result.owners[full];let field=field_of(owner.role);let flat=owner.row*q+owner.query;
            for side in 0..2 {
                let endpoint_field=field+side;let base=(role*2+side)*8;
                if observed(flat,endpoint_field)>0.5 {
                    let point=endpoint(owner,endpoint_field);
                    tokens[base]=point.token;offsets[base]=point.byte_offset;legal[base]=point.token!=t;
                    initial_logs[base]=if point.token==t {log_zero}else{0.0};
                    initial_none[role*2+side]=if point.token==t {0.0}else{log_zero};
                }else if committed_endpoint(owner,endpoint_field) {
                    let values=committed_values.as_ref().expect("committed values");
                    let bytes=committed_bytes.as_ref().expect("committed bytes");
                    let stats=committed_stats.as_ref().expect("committed statistics");
                    let summary=flat*COMMIT_STATISTICS+endpoint_field*ENDPOINT_STATISTICS;
                    let token=values[flat*5+endpoint_field+1] as usize;let byte=bytes[flat*4+endpoint_field] as usize;
                    debug_assert!(token<=t&&byte<context.byte_classes);
                    tokens[base]=token;offsets[base]=byte;legal[base]=token!=t;
                    initial_logs[base]=if stats[summary]==0.0 {log_zero}else{stats[summary].ln()};
                    initial_none[role*2+side]=if stats[summary+3]==0.0 {log_zero}else{stats[summary+3].ln()};
                }
            }
        }
        let mut token_logs=float(initial_logs,[endpoints,8],&device);
        let mut none_logs=float(initial_none,[endpoints,1],&device);
        let mut byte_probability=Tensor::ones([endpoints,8],&device);
        let mut byte_entropy=Tensor::zeros([endpoints,8],&device);
        let mut metadata=Vec::with_capacity(12);let mut endpoint_batches=Vec::with_capacity(4);
        for field in 0..4 {
            let mut active=Vec::with_capacity(scored);let mut queries=Vec::with_capacity(scored);let mut source_rows=Vec::with_capacity(scored);
            for (role,&full) in result.scored_roles.iter().enumerate() {
                let owner=&result.owners[full];let first=field_of(owner.role);let flat=owner.row*q+owner.query;
                if field>=first&&field<first+2&&observed(flat,field)<0.5&&!committed_endpoint(owner,field) {
                    active.push((role*2+field-first) as i32);queries.push(flat as i32);source_rows.push((owner.row*width) as i32);
                }
            }
            let n=active.len();if n==0 {continue;}
            debug_assert_index_bounds(&queries,b*q,"boundary unobserved query select and probability assignment");
            debug_assert_index_bounds(&active,endpoints,"boundary endpoint assignment");
            debug_assert_index_bounds(&source_rows,b*width,"boundary conditional byte source row offsets");
            let indices=int(queries,[n],&device);
            let outside=context.outside.clone().reshape([b*q,width]).select(0,indices.clone());
            let logits=token_log_marginals[field].clone().reshape([b*q,width]).select(0,indices.clone())
                .mask_fill(outside.clone(),f32::NEG_INFINITY);
            let absent=logits.clone().max_dim(1).equal_elem(f32::NEG_INFINITY).expand([n,width]);
            let probabilities=softmax(logits.mask_fill(absent.clone(),0.0),1).mask_fill(absent,0.0);
            result.token_probabilities[field]=result.token_probabilities[field].clone().reshape([b*q,width])
                .select_assign(0,indices.clone(),probabilities.clone(),IndexingUpdateOp::Assign).reshape([b,q,width]);
            let (rank_values,rank_tokens)=probabilities.clone().slice([0..n,0..t])
                .mask_fill(outside.slice([0..n,0..t]),-1.0).topk_with_indices(t.min(8),1);
            let k=t.min(8);
            let (rank_values,rank_tokens)=if k==8 {(rank_values,rank_tokens)} else {
                (Tensor::cat(vec![rank_values,Tensor::full([n,8-k],-1.0,&device)],1),
                    Tensor::cat(vec![rank_tokens,Tensor::full([n,8-k],t as i64,&device)],1))
            };
            let rank_tokens=rank_tokens.mask_fill(rank_values.clone().lower_elem(0.0),t as i64);
            let byte_query=step.pointers.byte_queries[field].clone().reshape([b*q,h]).select(0,indices)
                .unsqueeze_dim::<3>(1).expand([n,8,h]).reshape([n*8,h]);
            let source=(rank_tokens.clone()+int(source_rows,[n,1],&device)).reshape([n*8]);
            let bytes=softmax(head.byte_logits_selected(byte_query,context,source),1).reshape([n,8,context.byte_classes]);
            let byte_offsets=bytes.clone().argmax(2).reshape([n,8]);
            let byte_values=bytes.clone().gather(2,byte_offsets.clone().unsqueeze_dim::<3>(2)).reshape([n,8]);
            let entropies=probability_entropy(bytes.reshape([n*8,context.byte_classes])).reshape([n,8]);
            let endpoint_index=int(active.clone(),[n],&device);
            let rank_missing=rank_tokens.clone().equal_elem(t as i64).bool_or(rank_values.clone().equal_elem(0.0));
            token_logs=token_logs.select_assign(0,endpoint_index.clone(),log_probability_feature(rank_values.clone(),rank_missing),IndexingUpdateOp::Assign);
            let none_probability=probabilities.slice([0..n,t..width]);
            let none_zero=none_probability.clone().equal_elem(0.0);
            none_logs=none_logs.select_assign(0,endpoint_index.clone(),log_probability_feature(none_probability,none_zero),IndexingUpdateOp::Assign);
            byte_probability=byte_probability.select_assign(0,endpoint_index.clone(),byte_values,IndexingUpdateOp::Assign);
            byte_entropy=byte_entropy.select_assign(0,endpoint_index,entropies,IndexingUpdateOp::Assign);
            metadata.push(rank_tokens.reshape([n*8]));metadata.push(byte_offsets.reshape([n*8]));
            metadata.push(rank_values.greater_equal_elem(0.0).int().reshape([n*8]));endpoint_batches.push(active);
        }
        let metadata=if metadata.is_empty(){Vec::new()}else{host_int(&Tensor::cat(metadata,0))};
        let mut integer_offset=0;
        for batch in endpoint_batches {
            let len=batch.len()*8;
            debug_assert!(batch.iter().all(|&endpoint|endpoint >= 0 && (endpoint as usize) < endpoints),
                "boundary metadata endpoint index");
            for (row,endpoint) in batch.into_iter().enumerate() {for rank in 0..8 {
                let position=endpoint as usize*8+rank;let local=row*8+rank;
                debug_assert!(metadata[integer_offset+local] >= 0 && metadata[integer_offset+local] as usize <= t,
                    "boundary ranked token outside T+1={width}");
                debug_assert!(metadata[integer_offset+len+local] >= 0
                    && (metadata[integer_offset+len+local] as usize) < context.byte_classes,
                    "boundary ranked byte outside L={}",context.byte_classes);
                tokens[position]=metadata[integer_offset+local] as usize;
                offsets[position]=metadata[integer_offset+len+local] as usize;
                legal[position]=metadata[integer_offset+2*len+local]!=0;
            }}
            integer_offset+=3*len;
        }
        if let Some(stats)=&committed_stats {
            let mut indices=Vec::new();let mut probabilities=Vec::new();let mut entropies=Vec::new();
            for (role,&full) in result.scored_roles.iter().enumerate() {
                let owner=&result.owners[full];let flat=owner.row*q+owner.query;let first=field_of(owner.role);
                for side in 0..2 {
                    if !committed_endpoint(owner,first+side) {continue;}
                    indices.push((role*2+side) as i32);
                    let summary=flat*COMMIT_STATISTICS+(first+side)*ENDPOINT_STATISTICS;
                    probabilities.extend(std::iter::repeat_n(stats[summary+4],8));
                    entropies.extend(std::iter::repeat_n(stats[summary+6],8));
                }
            }
            if !indices.is_empty() {
                let n=indices.len();let indices=int(indices,[n],&device);
                byte_probability=byte_probability.select_assign(0,indices.clone(),float(probabilities,[n,8],&device),IndexingUpdateOp::Assign);
                byte_entropy=byte_entropy.select_assign(0,indices,float(entropies,[n,8],&device),IndexingUpdateOp::Assign);
            }
        }
        let count=scored*65;let mut sources=Vec::with_capacity(count*2);let mut interior=Vec::with_capacity(count*2);
        let mut widths=Vec::with_capacity(count);let mut buckets=Vec::with_capacity(count);let mut byte_offsets=Vec::with_capacity(count*2);
        let mut selections=[Vec::with_capacity(count),Vec::with_capacity(count)];
        let mut interior_ranges=Vec::with_capacity(count);
        let mut none_selections=[Vec::with_capacity(count),Vec::with_capacity(count)];let mut none=Vec::with_capacity(count);
        let mut query_indices=Vec::with_capacity(scored);
        #[cfg(test)]
        let mut candidate_tokens=Vec::with_capacity(count*2);
        for (role,&full) in result.scored_roles.iter().enumerate() {
            let owner=&result.owners[full];query_indices.push((owner.row*q+owner.query) as i32);
            let mut spans=[None;65];let mut valid=[false;65];
            let mut option_tokens=[[t;2];65];
            for option in 0..65 {
                let is_none=option==64;let si=role*16+if is_none {0} else {option/8};
                let ei=role*16+8+if is_none {0} else {option%8};
                let start=PointerEndpoint{token:tokens[si],byte_offset:offsets[si]};
                let end=PointerEndpoint{token:tokens[ei],byte_offset:offsets[ei]};
                let raw=context.raw_offset(owner.row,start).zip(context.raw_offset(owner.row,end));
                let own=|token:usize|context.token_offsets[owner.row].get(token).and_then(Option::as_ref)
                    .is_some_and(|token|token.document==owner.document);
                let allowed=!is_none&&(!committed_role(owner)||option==0)&&legal[si]&&legal[ei]
                    &&(committed_role(owner)||start.token<=end.token)
                    &&own(start.token)&&own(end.token)&&raw.is_some_and(|span|span.0<span.1&&overlaps_source(owner,span));
                if allowed {spans[option]=raw;}valid[option]=allowed||is_none;
                if !is_none {option_tokens[option]=[start.token,end.token];}
                let first=start.token.min(end.token);let last=start.token.max(end.token);
                let width=if allowed {last-first+1} else {0};
                sources.extend(if allowed {[(owner.row*t+start.token) as i32,(owner.row*t+end.token) as i32]} else {[(b*t) as i32;2]});
                interior.extend(if allowed&&width>2 {[(owner.row*(t+1)+first+1) as i32,(owner.row*(t+1)+last) as i32]} else {[0;2]});
                if allowed&&width>2 {interior_ranges.push((owner.row,first+1,last));}
                widths.push(width.saturating_sub(2).max(1) as f32);
                buckets.push(if width==0 {0} else {(usize::BITS-width.leading_zeros()) as i32});
                byte_offsets.extend(if is_none {[0;2]} else {[start.byte_offset as i32,end.byte_offset as i32]});
                #[cfg(test)]
                candidate_tokens.extend(if is_none {[t as i32;2]} else {[start.token as i32,end.token as i32]});
                selections[0].push(si as i32);selections[1].push(ei as i32);
                none_selections[0].push((role*2) as i32);none_selections[1].push((role*2+1) as i32);none.push(is_none);
            }
            result.spans.push(spans);result.tokens.push(option_tokens);result.valid.push(valid);
        }
        debug_assert_index_bounds(&sources,b*t+1,"boundary endpoint source select including dummy");
        debug_assert_index_bounds(&interior,b*(t+1),"boundary strict-interior prefix select");
        debug_assert_index_bounds(&buckets,65,"boundary width embedding select");
        debug_assert_index_bounds(&byte_offsets,context.byte_classes,"boundary candidate byte offsets");
        debug_assert_index_bounds(&query_indices,b*q,"boundary scored query select");
        debug_assert!(interior_ranges.iter().all(|&(row,start,end)|row < b && start <= end && end <= t),
            "boundary strict-interior source ranges");
        let none=boolean(none,[count],&device);let mut log_columns=Vec::with_capacity(2);
        let mut byte_columns=Vec::with_capacity(2);let mut entropy_columns=Vec::with_capacity(2);
        for (selection,none_selection) in selections.into_iter().zip(none_selections) {
            debug_assert_index_bounds(&selection,ranks,"boundary token and byte rank select");
            debug_assert_index_bounds(&none_selection,endpoints,"boundary NONE endpoint select");
            let index=int(selection,[count],&device);
            let selected=token_logs.clone().reshape([ranks]).select(0,index.clone());
            let none_log=none_logs.clone().reshape([endpoints]).select(0,int(none_selection,[count],&device));
            log_columns.push(selected.mask_where(none.clone(),none_log).unsqueeze_dim::<2>(1));
            byte_columns.push(byte_probability.clone().reshape([ranks]).select(0,index.clone()).mask_fill(none.clone(),1.0).unsqueeze_dim::<2>(1));
            entropy_columns.push(byte_entropy.clone().reshape([ranks]).select(0,index).mask_fill(none.clone(),0.0).unsqueeze_dim::<2>(1));
        }
        result.query=step.hidden.clone().reshape([b*q,h]).select(0,int(query_indices,[scored],&device));
        // Select operands before matmul: zero adjoints must not multiply dirty, unused source rows.
        let mut source_missing=vec![true;b*t+1];
        for &index in &sources {source_missing[index as usize]=false;}
        result.source_projection_missing=boolean(source_missing,[b*t+1,1],&device);
        result.interior_projection_missing=source_union_missing(b,t,interior_ranges,&device);
        result.source_indices=int(sources,[count,2],&device);result.interior_indices=int(interior,[count,2],&device);
        result.widths=float(widths,[count,1],&device);result.width_buckets=int(buckets,[count],&device);
        result.token_logp=Tensor::cat(log_columns,1);result.byte_probability=Tensor::cat(byte_columns,1);
        result.byte_entropies=Tensor::cat(entropy_columns,1);result.byte_offsets=int(byte_offsets,[count,2],&device);
        #[cfg(test)]
        {result.token_indices=int(candidate_tokens,[count,2],&device);}
        result
    }
}

impl BoundaryPairScorer {
    pub fn new(hidden: usize, device: &Device) -> Self {
        assert!(hidden > 0);
        let width = LEARNED_OUTPUT_WIDTH;
        let square = || LinearConfig::new(width, width).init(device);
        Self {
            mlp: LearnedOutputMlp::new(4 * hidden + WIDTH_FEATURES + 5, device),
            width_embedding: EmbeddingConfig::new(65, WIDTH_FEATURES).init(device),
            attention_query: square(), attention_key: square(), attention_value: square(), attention_output: square(),
            attention_norm: LayerNormConfig::new(width).init(device),
            score_projection: LinearConfig::new(width, 1).init(device),
        }
    }

    /// A lazy prediction view must not change the original parameters' initialization flags.
    /// Burn's plain `clone().set_require_grad(false)` shares and mutates those flags before
    /// initialization; a prediction-only first round would otherwise freeze later supervision.
    fn prediction_view(&self)->Self {
        use burn::module::{ModuleMapper,Param};
        struct PredictionParameters;
        impl ModuleMapper for PredictionParameters {
            fn map_float<const D:usize>(&mut self,param:Param<Tensor<D>>)->Param<Tensor<D>> {
                // Identity init-mapping forks only the deferred view. Its first read still
                // materializes the original parameter at the original RNG position.
                param.init_mapper(|value|value).set_require_grad(false)
            }
        }
        self.clone().map(&mut PredictionParameters)
    }

    fn project_source_inputs(&self,source:Tensor<2>,interior_source:Tensor<3>)->BoundarySourceProjection {
        let h=source.dims()[1];let width=LEARNED_OUTPUT_WIDTH;let [b,t,_]=interior_source.dims();
        // Match the dense path's lazy-parameter initialization before the first dropout draw.
        let width_features=self.width_embedding.weight.val();
        let weight=self.mlp.first.weight.val();
        debug_assert_eq!(weight.dims(),[4*h+WIDTH_FEATURES+5,width]);
        let block=|first,last|weight.clone().slice([first..last,0..width]);
        BoundarySourceProjection {
            start:source.clone().matmul(block(h,2*h)),end:source.matmul(block(2*h,3*h)),
            // Project tokens before cumsum: large source prefixes must not enter a matmul.
            interior:interior_source.reshape([b*t,h]).matmul(block(3*h,4*h)).reshape([b,t,width]),
            width:width_features.matmul(block(4*h,4*h+WIDTH_FEATURES)),
            scalar_weight:block(4*h+WIDTH_FEATURES,4*h+WIDTH_FEATURES+5),
            bias:self.mlp.first.bias.as_ref().map(|bias|bias.val().unsqueeze_dim::<2>(0)),
        }
    }

    fn project_query(&self,query:Tensor<2>,source:BoundarySourceProjection,interior:Tensor<2>)->BoundaryFirstProjection {
        let h=query.dims()[1];
        BoundaryFirstProjection {query:query.matmul(self.mlp.first.weight.val().slice([0..h,0..LEARNED_OUTPUT_WIDTH])),source,interior}
    }

    fn project_first(&self,query:Tensor<2>,source:Tensor<2>,interior_source:Tensor<3>)->BoundaryFirstProjection {
        let source=self.project_source_inputs(source,interior_source);
        let interior=source_prefix(source.interior.clone());
        self.project_query(query,source,interior)
    }

    /// Prepare once for rounds sharing the same source context, with their original candidate sets.
    /// Unused source rows are selected out before matmul, including unused real documents.
    /// `score_gradients` must be true if any consuming round has supervised score rows.
    pub fn prepare_source_projection(&self,rounds:&[BoundaryCandidates],score_gradients:bool)->Option<BoundarySourceProjection> {
        let mut scored=rounds.iter().filter(|round|!round.scored_roles.is_empty());
        let first=scored.next()?;let b=first.source_tokens.len();let t=first.tokens_per_row;
        let h=first.source.dims()[1];let device=first.source.device();
        let mut endpoint_missing=first.source_projection_missing.clone();
        let mut interior_missing=first.interior_projection_missing.clone();
        for round in scored {
            assert!(std::sync::Arc::ptr_eq(&first.source_tokens,&round.source_tokens),"boundary rounds must share a source context");
            debug_assert_eq!(round.source.dims(),[b*t,h]);
            endpoint_missing=endpoint_missing.bool_and(round.source_projection_missing.clone());
            interior_missing=interior_missing.bool_and(round.interior_projection_missing.clone());
        }
        let source=first.source_with_dummy().mask_fill(endpoint_missing,0.0);
        let interior_source=first.source.clone().reshape([b,t,h]).mask_fill(interior_missing,0.0);
        Some(if score_gradients||!device.is_autodiff() {
            self.project_source_inputs(source,interior_source)
        }else{
            self.prediction_view().project_source_inputs(source.inner().autodiff(),interior_source.inner().autodiff())
        })
    }

    pub fn candidates(&self,head:&PointerHead,context:&SourcePointerContext,state:&PointerState,step:&PointerStepOutput,
        token_log_marginals:&[Tensor<3>;4],commit:Option<&CommitState>)->BoundaryCandidates {
        BoundaryCandidates::prepare(Some(head),context,state,step,Some(token_log_marginals),commit,BoundaryObservations::Device)
    }

    /// Source-only refinement has no external endpoint observations, even after model commitments.
    pub fn candidates_unobserved(&self,head:&PointerHead,context:&SourcePointerContext,state:&PointerState,step:&PointerStepOutput,
        token_log_marginals:&[Tensor<3>;4],commit:Option<&CommitState>)->BoundaryCandidates {
        BoundaryCandidates::prepare(Some(head),context,state,step,Some(token_log_marginals),commit,BoundaryObservations::Unobserved)
    }


    /// The mask is in compact scored-role order; observed roles never enter this method.
    /// Known CE rows run first with gradients, then required prediction-only rows without score gradients.
    pub fn forward(&self,candidates:&BoundaryCandidates,score_gradients:&[bool])->BoundaryPairOutput {
        candidates.output(self.forward_logits(candidates,score_gradients,None))
    }

    /// Reuse invariant projections while preserving each round's query and gradient policy.
    pub fn forward_with_source_projection(&self,candidates:&BoundaryCandidates,score_gradients:&[bool],
        source:&BoundarySourceProjection)->BoundaryPairOutput {
        candidates.output(self.forward_logits(candidates,score_gradients,Some(source)))
    }

    /// Post-rollout training rows from all retained span rounds, in round/known-role order.
    /// Prediction-only logits/readouts are unused here, but their original dropout draws are retained.
    pub fn supervised_round_logits(&self,rounds:&[BoundaryCandidates],targets:&[BoundaryTargets],
        source:Option<&BoundarySourceProjection>)->Tensor<2> {
        assert_eq!(rounds.len(),targets.len());
        let device=rounds.first().expect("a retained boundary round").query.device();
        let fresh_source=if source.is_none() {self.prepare_source_projection(rounds,targets.iter().any(|target|target.count>0))}else{None};
        let source=source.or(fresh_source.as_ref());
        let mut projections=Vec::with_capacity(rounds.len());let mut rows=Vec::new();let mut draws=Vec::new();
        for (round,(candidates,targets)) in rounds.iter().zip(targets).enumerate() {
            assert_eq!(targets.score_gradients.len(),candidates.scored_roles.len());
            let known=targets.score_gradients.iter().enumerate().filter_map(|(row,&known)|known.then_some(row)).collect::<Vec<_>>();
            projections.push(if known.is_empty() {None}else {
                let query=candidates.query.clone().select(0,int(known.iter().map(|&row|row as i32).collect(),[known.len()],&device));
                Some(match source {
                    Some(source)=>self.project_query(query,source.clone(),
                        source_prefix(source.interior.clone().mask_fill(candidates.interior_projection_missing.clone(),0.0))),
                    None=>self.project_first(query,candidates.source_with_dummy()
                        .mask_fill(candidates.source_projection_missing.clone(),0.0),candidates.interior_source()),
                })
            });
            for first in (0..known.len()).step_by(TILE) {
                let real=(known.len()-first).min(TILE);
                draws.push(self.draw_compare_dropout(real.next_power_of_two(),&device).slice(0,real*65));
            }
            // The former forward scored unknown roles without gradients after the known roles.
            // Keep both original padded Bernoulli draws even though no consumer needs those logits.
            let predictions=candidates.scored_roles.len()-known.len();
            for first in (0..predictions).step_by(TILE) {
                let real=(predictions-first).min(TILE);
                let _=self.draw_compare_dropout(real.next_power_of_two(),&device);
            }
            rows.extend(known.into_iter().enumerate().map(|(compact,row)|(round,row,compact)));
        }
        if rows.is_empty() {return Tensor::zeros([0,65],&device);}
        let draw=LearnedOutputDropout::cat(draws);let mut logits=Vec::with_capacity(rows.len().div_ceil(TILE));
        for first in (0..rows.len()).step_by(TILE) {
            let end=(first+TILE).min(rows.len());let real=end-first;let execution=real.next_power_of_two();
            let mut inputs=Vec::new();let mut outside=Vec::with_capacity(execution*65);let mut cursor=first;
            while cursor<end {
                let round=rows[cursor].0;let mut next=cursor+1;
                while next<end&&rows[next].0==round {next+=1;}
                let selected=rows[cursor..next].iter().map(|&(_,row,_)|row).collect::<Vec<_>>();
                let queries=rows[cursor..next].iter().map(|&(_,_,compact)|compact).collect::<Vec<_>>();
                let candidates=&rounds[round];
                inputs.push(self.option_first(candidates,projections[round].as_ref().expect("known round projection"),
                    &selected,&queries,selected.len(),true));
                for row in selected {outside.extend(candidates.valid[row].iter().map(|&valid|!valid));}
                cursor=next;
            }
            if execution>real {inputs.push(Tensor::zeros([(execution-real)*65,LEARNED_OUTPUT_WIDTH],&device));}
            for _ in real..execution {outside.extend((0..65).map(|option|option!=64));}
            let input=if inputs.len()==1 {inputs.pop().unwrap()}else{Tensor::cat(inputs,0)};
            let draw=draw.slice(first*65,end*65).padded(real*65,execution*65);
            logits.push(self.compare_options_impl(input,boolean(outside,[execution,65],&device),Some(&draw)).0.slice([0..real]));
        }
        if logits.len()==1 {logits.pop().unwrap()}else{Tensor::cat(logits,0)}
    }

    fn draw_compare_dropout(&self,roles:usize,device:&Device)->LearnedOutputDropout {
        let draw=self.mlp.draw_dropout(roles*65,device);
        // Match lazy initialization between the second dropout and the next original tile.
        for layer in [&self.attention_query,&self.attention_key,&self.attention_value,&self.attention_output] {
            let _=layer.weight.val();let _=layer.bias.as_ref().map(|bias|bias.val());
        }
        let _=self.attention_norm.gamma.val();let _=self.attention_norm.beta.as_ref().map(|beta|beta.val());
        let _=self.score_projection.weight.val();let _=self.score_projection.bias.as_ref().map(|bias|bias.val());
        draw
    }

    /// Execute every score/dropout call in its original order, without decoding unused outputs.
    pub fn forward_logits(&self,candidates:&BoundaryCandidates,score_gradients:&[bool],
        source:Option<&BoundarySourceProjection>)->Tensor<2> {
        use burn::tensor::IndexingUpdateOp;
        let n=candidates.scored_roles.len();let device=candidates.query.device();
        assert!(n>0,"observed roles must use fixed_output");
        assert_eq!(score_gradients.len(),n,"one gradient policy per predicted role");
        let known=score_gradients.iter().filter(|&&value|value).count();
        let mut supervised=Vec::with_capacity(known);let mut predictions=Vec::with_capacity(n-known);
        for (row,&enabled) in score_gradients.iter().enumerate() {
            if enabled {supervised.push(row);} else {predictions.push(row);}
        }
        let prediction_scorer=if known==0&&device.is_autodiff() {
            Some(self.prediction_view())
        } else {None};
        let score_input=|value:Tensor<2>| {
            if known>0||!device.is_autodiff() {value} else {value.inner().autodiff()}
        };
        let scorer=prediction_scorer.as_ref().unwrap_or(self);
        // Source/width projections are shared across rounds, tiles and gradient policies.
        let projection=if let Some(source)=source {
            let source=if known>0||!device.is_autodiff() {source.clone()}else{source.without_grad()};
            // Keep each round's original prefix summation, including its unused-token zeros.
            let interior=source_prefix(source.interior.clone().mask_fill(candidates.interior_projection_missing.clone(),0.0));
            scorer.project_query(score_input(candidates.query.clone()),source,interior)
        }else{
            let interior_source=candidates.interior_source();
            let interior_source=if known>0||!device.is_autodiff() {interior_source}else{interior_source.inner().autodiff()};
            scorer.project_first(score_input(candidates.query.clone()),
                score_input(candidates.source_with_dummy()).mask_fill(candidates.source_projection_missing.clone(),0.0),interior_source)
        };
        let mut logits=Tensor::full([n,65],f32::NEG_INFINITY,&device);
        if !supervised.is_empty() {
            let values=self.score_rows(candidates,&projection,&supervised,true);
            logits=logits.select_assign(0,int(supervised.into_iter().map(|row|row as i32).collect(),[known],&device),values,IndexingUpdateOp::Assign);
        }
        if !predictions.is_empty() {
            let values=if device.is_autodiff() {
                let scorer=prediction_scorer.unwrap_or_else(||self.prediction_view());
                scorer.score_rows(candidates,&projection.without_grad(),&predictions,false)
            } else {self.score_rows(candidates,&projection,&predictions,false)};
            logits=logits.select_assign(0,int(predictions.into_iter().map(|row|row as i32).collect(),[n-known],&device),values,IndexingUpdateOp::Assign);
        }
        logits
    }

    fn score_rows(&self,candidates:&BoundaryCandidates,projection:&BoundaryFirstProjection,rows:&[usize],score_gradients:bool)->Tensor<2> {
        let n=rows.len();let device=candidates.query.device();
        debug_assert!(rows.iter().all(|&row|row < candidates.scored_roles.len() && row <= i32::MAX as usize),
            "boundary score rows must address compact scored roles");
        debug_assert!(candidates.scored_roles.len().saturating_mul(65) <= i32::MAX as usize,
            "boundary flattened option indices must fit i32");
        debug_assert_eq!(candidates.source_indices.dims(),[candidates.scored_roles.len()*65,2]);
        debug_assert_eq!(candidates.interior_indices.dims(),candidates.source_indices.dims());
        let mut logits=Vec::with_capacity(n.div_ceil(TILE));
        for begin in (0..n).step_by(TILE) {
            let end=(begin+TILE).min(n);let real=end-begin;let execution=real.next_power_of_two();
            let first=self.option_first(candidates,projection,&rows[begin..end],&rows[begin..end],execution,score_gradients);
            let mut outside=Vec::with_capacity(execution*65);
            for &row in &rows[begin..end] {outside.extend(candidates.valid[row].iter().map(|&value|!value));}
            for _ in real..execution {outside.extend((0..65).map(|option|option!=64));}
            logits.push(self.compare_options(first,boolean(outside,[execution,65],&device)).0.slice([0..real,0..65]));
        }
        if logits.len()==1 {logits.pop().unwrap()} else {Tensor::cat(logits,0)}
    }

    fn option_first(&self,candidates:&BoundaryCandidates,projection:&BoundaryFirstProjection,rows:&[usize],
        query_rows:&[usize],execution:usize,score_gradients:bool)->Tensor<2> {
        let real=rows.len();let count=execution*65;let real_count=real*65;let device=candidates.query.device();
        let score_input=|value:Tensor<2>| {
            if score_gradients||!device.is_autodiff() {value} else {value.inner().autodiff()}
        };
        let row_index=int(query_rows.iter().map(|&row|row as i32).collect(),[real],&device);
        let flat_index=int(rows.iter().flat_map(|&row|(row*65..(row+1)*65).map(|index|index as i32)).collect(),[real_count],&device);
        let pad_float=|value:Tensor<2>| {
            if real==execution {return value;}let width=value.dims()[1];
            Tensor::cat(vec![value,Tensor::zeros([count-real_count,width],&device)],0)
        };
        let pad_int=|value:Tensor<2,Int>| {
            if real==execution {return value;}let width=value.dims()[1];
            Tensor::cat(vec![value,Tensor::zeros([count-real_count,width],&device)],0)
        };
        let indices=pad_int(candidates.source_indices.clone().select(0,flat_index.clone()));
        let interior_indices=pad_int(candidates.interior_indices.clone().select(0,flat_index.clone()));
        let widths=pad_float(candidates.widths.clone().select(0,flat_index.clone())).clamp_min(1.0);
        let queries=projection.query.clone().select(0,row_index);
        let queries=if real==execution {queries} else {Tensor::cat(vec![queries,Tensor::zeros([execution-real,LEARNED_OUTPUT_WIDTH],&device)],0)};
        let none=Tensor::<1,Int>::arange(0..65,&device).equal_elem(64).float().reshape([1,65,1]).expand([execution,65,1]).reshape([count,1]);
        let buckets=pad_int(candidates.width_buckets.clone().select(0,flat_index.clone()).reshape([real_count,1]));
        let scalars=Tensor::cat(vec![pad_float(score_input(candidates.token_logp.clone()).select(0,flat_index.clone())),
            pad_float(score_input(candidates.byte_probability.clone()).select(0,flat_index)),none],1);
        projection.options(queries,indices,interior_indices,widths,buckets,scalars)
    }

    /// All neural comparisons share one execution row shape; roles never attend to another role.
    fn compare_options(&self,first:Tensor<2>,outside:Tensor<2,Bool>)->(Tensor<2>,Tensor<3>) {
        self.compare_options_impl(first,outside,None)
    }

    fn compare_options_impl(&self,first:Tensor<2>,outside:Tensor<2,Bool>,draw:Option<&LearnedOutputDropout>)->(Tensor<2>,Tensor<3>) {
        let rows=outside.dims()[0];
        let hidden=match draw {
            Some(draw)=>self.mlp.forward_from_first_linear_with_dropout(first,draw),
            None=>self.mlp.forward_from_first_linear(first),
        }.reshape([rows,65,512]).mask_fill(outside.clone().unsqueeze_dim::<3>(2),0.0);
        let split=|value:Tensor<3>|value.reshape([rows,65,4,128]).swap_dims(1,2);
        let q=split(row_linear(&self.attention_query,hidden.clone()));
        let k=split(row_linear(&self.attention_key,hidden.clone()));
        let v=split(row_linear(&self.attention_value,hidden.clone()));
        let attention=softmax((q.matmul(k.swap_dims(2,3))/(128.0f64).sqrt())
            .mask_fill(attention_outside_mask(outside.clone()),f32::NEG_INFINITY),3);
        let compared=self.attention_norm.forward(hidden+row_linear(&self.attention_output,
            attention.matmul(v).swap_dims(1,2).reshape([rows,65,512])))
            .mask_fill(outside.clone().unsqueeze_dim::<3>(2),0.0);
        let scores=row_linear(&self.score_projection,compared.clone()).reshape([rows,65])
            .mask_fill(outside,f32::NEG_INFINITY);
        (scores,compared)
    }
}

#[derive(Debug, Clone)]
pub enum BoundaryGold { Unknown, None, Spans(Vec<(usize,usize)>) }
#[derive(Debug, Clone)]
pub struct BoundaryTargets {
    rows:Tensor<1,Int>,labels:Tensor<2>,weights:Tensor<1>,pub count:usize,
    /// Known CE rows, in compact `BoundaryCandidates::scored_roles` order.
    pub score_gradients:Vec<bool>,
}
impl BoundaryTargets {
    /// Missing top-eight gold spans have exactly zero weight, never an invented NONE label.
    pub fn new(candidates:&BoundaryCandidates,gold:&[BoundaryGold],weights:&[f32],device:&Device)->Result<Self,String> {
        if gold.len()!=candidates.owners.len() || weights.len()!=gold.len() {return Err("boundary targets do not match query roles".into());}
        if weights.iter().any(|weight|!weight.is_finite()||*weight<0.0) {return Err("boundary weights must be finite and nonnegative".into());}
        let scored=candidates.scored_roles.len();
        let mut rows=Vec::with_capacity(scored);let mut labels=Vec::with_capacity(scored*65);
        let mut active_weights=Vec::with_capacity(scored);let mut score_gradients=vec![false;scored];
        for (row,&full) in candidates.scored_roles.iter().enumerate() {
            let matching:Vec<_>=match &gold[full] {BoundaryGold::Unknown=>Vec::new(),BoundaryGold::None=>vec![64],
                BoundaryGold::Spans(spans)=>(0..64).filter(|&option|candidates.valid[row][option]
                    &&candidates.spans[row][option].is_some_and(|span|spans.contains(&span))).collect()};
            if weights[full]==0.0||matching.is_empty() {continue;}
            rows.push(row as i32);active_weights.push(weights[full]);score_gradients[row]=true;
            let mut label=[0.0;65];for &option in &matching {label[option]=1.0;}labels.extend(label);
        }
        let count=rows.len();
        debug_assert_index_bounds(&rows,scored,"boundary CE scored-row select");
        Ok(Self{rows:int(rows,[count],device),labels:float(labels,[count,65],device),
            weights:float(active_weights,[count],device),count,score_gradients})
    }
    pub fn loss(&self,output:&BoundaryPairOutput)->Tensor<1> {
        self.loss_logits(&output.logits)
    }
    pub fn weights(&self)->Tensor<1> {self.weights.clone()}
    pub fn loss_logits(&self,logits:&Tensor<2>)->Tensor<1> {
        debug_assert_eq!(logits.dims(),[self.score_gradients.len(),65]);
        debug_assert_eq!(self.rows.dims(),[self.count]);
        if self.count==0 {
            let [rows,options]=logits.dims();
            return zero_loss(logits.clone().reshape([rows*options]));
        }
        self.known_row_losses(logits).sum()/self.weights.clone().sum()
    }
    /// Weighted union-event losses in compact known-row order, before document normalization.
    pub fn known_row_losses(&self,logits:&Tensor<2>)->Tensor<1> {
        debug_assert_eq!(logits.dims(),[self.score_gradients.len(),65]);
        debug_assert_eq!(self.rows.dims(),[self.count]);
        self.known_logits_losses(logits.clone().select(0,self.rows.clone()))
    }
    fn known_logits_losses(&self,logits:Tensor<2>)->Tensor<1> {
        // Equivalent source coordinates form one gold-span event, not competing target classes.
        let logs=log_softmax(logits,1).mask_fill(self.labels.clone().equal_elem(0.0),f32::NEG_INFINITY);
        let maximum=logs.clone().max_dim(1);
        let log_event=(logs-maximum.clone()).exp().sum_dim(1).log()+maximum;
        log_event.reshape([self.count]).neg()*self.weights.clone()
    }
    /// One union-event graph over all known rows; no per-document label or log-softmax copies.
    pub fn round_row_losses(rounds:&[Self],known_logits:Tensor<2>)->Tensor<1> {
        let count=rounds.iter().map(|round|round.count).sum::<usize>();
        assert_eq!(known_logits.dims(),[count,65]);
        if count==0 {return Tensor::zeros([0],&known_logits.device());}
        let labels=Tensor::cat(rounds.iter().filter(|round|round.count>0).map(|round|round.labels.clone()).collect(),0);
        let weights=Tensor::cat(rounds.iter().filter(|round|round.count>0).map(|round|round.weights.clone()).collect(),0);
        let logs=log_softmax(known_logits,1).mask_fill(labels.equal_elem(0.0),f32::NEG_INFINITY);
        let maximum=logs.clone().max_dim(1);
        let log_event=(logs-maximum.clone()).exp().sum_dim(1).log()+maximum;
        log_event.reshape([count]).neg()*weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;
    use crate::pointer::{PointerLogits, SourcePointerDocument};
    use crate::state::StepOutput;

    // NdArray initialization and dropout share one process RNG, including unrelated parallel tests.
    // Run RNG-order assertions alone rather than locking only some of its consumers.
    fn isolated_rng_test(name:&str)->bool {
        const CHILD:&str="DRE_BOUNDARY_RNG_TEST";
        let name=name.strip_prefix(concat!(env!("CARGO_CRATE_NAME"),"::")).expect("test module path");
        let current=std::thread::current();
        assert_eq!(current.name(),Some(name),"RNG subprocess must select the running test");
        if std::env::var(CHILD).as_deref()==Ok(name) {return false;}
        let status=std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact",name,"--nocapture","--test-threads=1"])
            .env(CHILD,name).status().expect("isolated RNG test process");
        assert!(status.success(),"isolated RNG test failed: {name}");
        true
    }
    use crate::plan::SlotPlan;
    use dre_core::DocumentLayout;
    fn factorized_log_marginals(step:&PointerStepOutput)->[Tensor<3>;4] {
        std::array::from_fn(|field|log_softmax(step.pointers.token[field].clone(),2))
    }

    fn first_projection_case(device:&Device,h:usize) {
        let scorer=BoundaryPairScorer::new(h,device);
        struct InitializeParameters;
        impl burn::module::ModuleVisitor for InitializeParameters {
            fn visit_float<const D:usize>(&mut self,param:&burn::module::Param<Tensor<D>>) {
                let _=param.val();
            }
        }
        scorer.visit(&mut InitializeParameters);
        let roles=3;let execution=4;let count=execution*65;let real_count=roles*65;
        let mut endpoints=Vec::with_capacity(count*2);let mut interiors=Vec::with_capacity(count*2);
        let mut widths=Vec::with_capacity(count);let mut buckets=Vec::with_capacity(count);
        for role in 0..execution {for option in 0..65 {
            let padded=role==roles;let absent=option==64||option%7==0;
            let row=role%2;
            let start=row*8+option%6;let end=start+(option/8)%3;
            endpoints.extend(if padded {[0,0]}else if absent {[16,16]}else{[start as i32,end as i32]});
            let has_interior=!padded&&!absent&&option%4==0;
            interiors.extend(if has_interior {[(row*9+1) as i32,(row*9+7) as i32]}else{[0,0]});
            widths.push(if has_interior {6.0}else{1.0});
            buckets.push(if padded||absent {0}else{1+(option%3) as i32});
        }}
        let endpoints=int(endpoints,[count,2],device);let interiors=int(interiors,[count,2],device);
        let widths=float(widths,[count,1],device);let buckets=int(buckets,[count,1],device);
        let none=float((0..count).map(|index|if index%65==64 {1.0}else{0.0}).collect(),[count,1],device);
        let evaluate=|projected:bool| {
            let source=float((0..16*h).map(|index|((index%37) as f32-17.0)/43.0).collect(),[2,8,h],device).require_grad();
            let query=float((0..roles*h).map(|index|((index%29) as f32-13.0)/31.0).collect(),[roles,h],device).require_grad();
            let scalar=float((0..real_count*4).map(|index|((index%19) as f32-8.0)/23.0).collect(),[real_count,4],device).require_grad();
            let scalars=Tensor::cat(vec![Tensor::cat(vec![scalar.clone(),Tensor::zeros([count-real_count,4],device)],0),none.clone()],1);
            let prefix=Tensor::cat(vec![Tensor::zeros([2,1,h],device),source.clone().cumsum(1)],1).reshape([18,h]);
            let sources=Tensor::cat(vec![source.clone().reshape([16,h]),Tensor::zeros([1,h],device)],0);
            let column=|indices:Tensor<2,Int>,side|indices.slice([0..count,side..side+1]).reshape([count]);
            let first=if projected {
                let projection=scorer.project_first(query.clone(),sources,source.clone());
                let queries=Tensor::cat(vec![projection.query.clone(),Tensor::zeros([execution-roles,LEARNED_OUTPUT_WIDTH],device)],0);
                projection.options(queries,endpoints.clone(),interiors.clone(),widths.clone(),buckets.clone(),scalars)
            } else {
                // Original assembly and one dense linear, including its padded source-index-zero rows.
                let queries=Tensor::cat(vec![query.clone(),Tensor::zeros([execution-roles,h],device)],0)
                    .unsqueeze_dim::<3>(1).expand([execution,65,h]).reshape([count,h]);
                let interior=(prefix.clone().select(0,column(interiors.clone(),1))
                    -prefix.select(0,column(interiors.clone(),0)))/widths.clone();
                scorer.mlp.first.forward(Tensor::cat(vec![queries,
                    sources.clone().select(0,column(endpoints.clone(),0)),sources.select(0,column(endpoints.clone(),1)),interior,
                    scorer.width_embedding.forward(buckets.clone()).reshape([count,WIDTH_FEATURES]),scalars],1))
            };
            let preactivations=host_float(&first);
            device.seed(830541);
            let output=scorer.mlp.forward_from_first_linear(first.clone());
            let values=host_float(&output);
            let next_rng=host_float(&Tensor::<1>::random([17],Distribution::Uniform(0.0,1.0),device));
            let upstream=float((0..count*LEARNED_OUTPUT_WIDTH).map(|index|((index%23) as f32-10.0)/71.0).collect(),
                [count,LEARNED_OUTPUT_WIDTH],device);
            let gradients=((output*upstream.clone()).sum()+(first*upstream).sum()*0.03).backward();
            let gradients=vec![
                host_float(&source.grad(&gradients).expect("source gradient")),
                host_float(&query.grad(&gradients).expect("query gradient")),
                host_float(&scalar.grad(&gradients).expect("scalar gradient")),
                host_float(&scorer.mlp.first.weight.val().grad(&gradients).expect("first weight gradient")),
                host_float(&scorer.mlp.first.bias.as_ref().unwrap().val().grad(&gradients).expect("first bias gradient")),
                host_float(&scorer.width_embedding.weight.val().grad(&gradients).expect("width embedding gradient")),
                host_float(&scorer.mlp.second.weight.val().grad(&gradients).expect("second weight gradient")),
            ];
            (preactivations,values,next_rng,gradients)
        };
        let expected=evaluate(false);let actual=evaluate(true);
        let close=|name:&str,actual:&[f32],expected:&[f32],absolute:f32,relative:f32| {
            assert_eq!(actual.len(),expected.len(),"{name} shape");
            for (index,(&actual,&expected)) in actual.iter().zip(expected).enumerate() {
                assert!(actual.is_finite()&&expected.is_finite()&&(actual-expected).abs()<=absolute+relative*expected.abs(),
                    "{name}[{index}] projected={actual} dense={expected}");
            }
        };
        close("first preactivations",&actual.0,&expected.0,2e-5,2e-4);
        close("MLP outputs with dropout",&actual.1,&expected.1,4e-5,4e-4);
        assert_eq!(actual.2,expected.2,"projection reuse must preserve dropout shape, order and RNG consumption");
        for (index,(actual,expected)) in actual.3.iter().zip(&expected.3).enumerate() {
            close(&format!("gradient {index}"),actual,expected,2e-4,5e-4);
            assert!(actual.iter().any(|value|value.abs()>1e-7),"gradient {index} must not be detached");
        }
    }

    fn long_row_interior_projection_case(device:&Device) {
        use burn::module::Param;
        let h=64;let output=LEARNED_OUTPUT_WIDTH;
        // A large shared source component cancels in each output. Projecting cumulative
        // source sums first loses the small differences, even with full IEEE FP32 matmul.
        let weights:Vec<_>=(0..h*output).map(|index| {
            let channel=index/output;let column=index%output;let first=column%(h/2);
            let value=(1+column%15) as f32/128.0;
            if channel==first {value}else if channel==first+h/2 {-value}else{0.0}
        }).collect();
        let weight=float(weights.clone(),[h,output],device);
        let mut full_weights=vec![0.0;(4*h+WIDTH_FEATURES+5)*output];
        full_weights[3*h*output..4*h*output].copy_from_slice(&weights);
        let mut scorer=BoundaryPairScorer::new(h,device);
        scorer.mlp.first.weight=Param::from_tensor(float(full_weights,[4*h+WIDTH_FEATURES+5,output],device).require_grad());
        for t in [512,4096] {
            let values:Vec<_>=(0..t*h).map(|index| {
                let token=index/h;let channel=index%h;
                32.0+(((token*7+channel*13)%37) as f32-18.0)/1024.0
            }).collect();
            let source=float(values.clone(),[1,t,h],device);
            let spans=[(t-19,t-18),(t-13,t-11),(t-7,t-4)];
            let first=int(spans.iter().map(|&(first,_)|first as i32).collect(),[spans.len()],device);
            let last=int(spans.iter().map(|&(_,last)|last as i32).collect(),[spans.len()],device);
            let lengths=float(spans.iter().map(|&(first,last)|(last-first) as f32).collect(),[spans.len(),1],device);
            let means=|prefix:Tensor<2>| {
                (prefix.clone().select(0,last.clone())-prefix.select(0,first.clone()))/lengths.clone()
            };
            let prefix=source_prefix(source.clone());
            let old=host_float(&means(prefix.clone()).matmul(weight.clone()));
            let previous=host_float(&means(prefix.matmul(weight.clone())));
            let projection=scorer.project_first(Tensor::zeros([1,h],device),Tensor::zeros([1,h],device),source);
            let actual=host_float(&means(projection.interior));
            let mut errors=[0.0f64;3];
            for (span,&(first,last)) in spans.iter().enumerate() {for column in 0..output {
                let expected=(0..h).map(|channel| {
                    (first..last).map(|token|f64::from(values[token*h+channel])).sum::<f64>()
                        /(last-first) as f64*f64::from(weights[channel*output+column])
                }).sum::<f64>();
                for (error,result) in errors.iter_mut().zip([&old,&previous,&actual]) {
                    let value=f64::from(result[span*output+column]);
                    assert!(value.is_finite(),"nonfinite late interior at T={t}");
                    *error=error.max((value-expected).abs());
                }
            }}
            eprintln!("boundary interior T={t} max_abs_error: dense={} prefix_then_project={} token_then_prefix={}",errors[0],errors[1],errors[2]);
            assert!(errors[2]<=errors[0]+5e-7,"token projection must be no worse than the old dense path: {errors:?}");
            assert!(errors[2]<=5e-7,"late short-span projection must retain small source differences: {errors:?}");
            assert!(errors[1]>5e-5,"regression must expose projecting large source prefixes: {errors:?}");
        }
    }

    #[test]
    fn boundary_first_projection_matches_dense_preactivations_outputs_gradients_and_dropout_cpu() {
        if isolated_rng_test(concat!(module_path!(),"::boundary_first_projection_matches_dense_preactivations_outputs_gradients_and_dropout_cpu")) {return;}
        first_projection_case(&Device::ndarray().autodiff(),8);
        first_projection_case(&Device::ndarray().autodiff(),512);
        long_row_interior_projection_case(&Device::ndarray().autodiff());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn boundary_first_projection_matches_dense_preactivations_outputs_gradients_and_dropout_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        first_projection_case(&dre_core::gpu_device().autodiff(),512);
        long_row_interior_projection_case(&dre_core::gpu_device().autodiff());
    }


    fn fixture(device:&Device)->(BoundaryPairScorer,PointerHead,SourcePointerContext,PointerState,PointerStepOutput,Tensor<3>) {
        let layout=DocumentLayout::packed(vec![vec![3,2],vec![2],vec![]],8);
        let plan=SlotPlan::queries(&layout,&[vec![1,1],vec![1],vec![]]).unwrap().with_slot_padding(4);
        let source=float((0..96).map(|i|(i as f32-37.5)/51.0).collect(),[3,8,4],device).require_grad();
        let head=PointerHead::new(4,device);
        let documents=[
            SourcePointerDocument{row:0,document:0,first_token:0,text:"AéZ",token_offsets:&[(0,1),(1,3),(3,4)]},
            SourcePointerDocument{row:0,document:1,first_token:3,text:"xy",token_offsets:&[(0,1),(1,2)]},
            SourcePointerDocument{row:1,document:0,first_token:0,text:"β!",token_offsets:&[(0,2),(2,3)]},
        ];
        let context=SourcePointerContext::new(&plan,source.clone(),&documents,head.none.val()).unwrap();
        let state=PointerState::masked(&context);
        let hidden=float((0..48).map(|i|(i as f32-19.0)/31.0).collect(),[3,4,4],device).require_grad();
        let scores=float((0..108).map(|i|2.0-(i%9) as f32/3.0).collect(),[3,4,9],device).mask_fill(context.outside.clone(),f32::NEG_INFINITY);
        let pointers=PointerLogits{
            token:std::array::from_fn(|_|scores.clone()),
            byte:std::array::from_fn(|_|Tensor::zeros([3,4,3],device)),
            // Separate endpoint queries make every first-character gold span reachable.
            // Identical byte queries can collapse both ends onto a shared piece boundary.
            byte_queries:std::array::from_fn(|field| hidden.clone()+float(
                if field%2==0 {vec![0.0,32.0,0.0,0.0]} else {vec![32.0,0.0,0.0,0.0]},
                [1,1,4],device)),
        };
        let annotations=StepOutput{relation:Tensor::zeros([3,4,3],device),evidence_start:Tensor::zeros([3,4,8],device),evidence_end:Tensor::zeros([3,4,8],device)};
        (BoundaryPairScorer::new(4,device),head,context,state,PointerStepOutput{annotations,pointers,hidden},source)
    }
    #[test]
    fn a5_boundary_prediction_only_lazy_first_call_preserves_later_supervised_gradients_cpu() {
        if isolated_rng_test(concat!(module_path!(),"::a5_boundary_prediction_only_lazy_first_call_preserves_later_supervised_gradients_cpu")) {return;}
        use burn::module::{ModuleVisitor,Param};
        struct Check<'a> {gradients:&'a burn::tensor::Gradients,supervised:bool}
        impl ModuleVisitor for Check<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                let value=param.val();
                assert!(value.is_require_grad(),"prediction-only initialization must not freeze an original training parameter");
                assert_eq!(value.grad(self.gradients).is_some(),self.supervised,"parameter gradient presence follows supervision");
            }
        }
        let device=Device::ndarray().autodiff();
        for shared_source in [false,true] {
            device.seed(519460);
            let (scorer,head,context,state,step,source)=fixture(&device);
            let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
            let prediction_source=if shared_source {scorer.prepare_source_projection(std::slice::from_ref(&candidates),false)}else{None};
            let logits=scorer.forward_logits(&candidates,&vec![false;candidates.scored_roles.len()],prediction_source.as_ref());
            assert!(!logits.is_require_grad(),"prediction-only logits must remain detached");
            let anchor=Tensor::<1>::ones([1],&device).require_grad();let gradients=anchor.sum().backward();
            scorer.visit(&mut Check {gradients:&gradients,supervised:false});
            assert!(source.grad(&gradients).is_none());assert!(step.hidden.grad(&gradients).is_none());
            let targets=BoundaryTargets::new(&candidates,&vec![BoundaryGold::None;candidates.owners.len()],
                &vec![1.0;candidates.owners.len()],&device).unwrap();
            let supervised_source=if shared_source {scorer.prepare_source_projection(std::slice::from_ref(&candidates),true)}else{None};
            let logits=scorer.forward_logits(&candidates,&targets.score_gradients,supervised_source.as_ref());
            let loss=targets.loss_logits(&logits);assert!(host_float(&loss)[0].is_finite());
            let gradients=loss.backward();scorer.visit(&mut Check {gradients:&gradients,supervised:true});
            for values in [host_float(&source.grad(&gradients).expect("later supervised source gradient")),
                host_float(&step.hidden.grad(&gradients).expect("later supervised query gradient"))] {
                assert!(values.iter().all(|value|value.is_finite()));
            }
        }
    }

    #[test]
    fn a5_boundary_posthoc_rounds_match_reference_dropout_rng_outputs_and_all_gradients_cpu() {
        if isolated_rng_test(concat!(module_path!(),"::a5_boundary_posthoc_rounds_match_reference_dropout_rng_outputs_and_all_gradients_cpu")) {return;}
        use std::collections::BTreeMap;
        use burn::module::{ModuleVisitor,Param};
        use crate::learned_output::DocumentRoundReduction;
        struct Collect<'a> {gradients:&'a burn::tensor::Gradients,values:Vec<Option<Vec<f32>>>}
        impl ModuleVisitor for Collect<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                let value=param.val();
                assert!(value.is_require_grad(),"prediction-only views must preserve the original training parameters");
                self.values.push(value.grad(self.gradients).map(|value|host_float(&value)));
            }
        }
        let device=Device::ndarray().autodiff();
        for (dropout,missing_round) in [(0.0,1),(0.1,1),(0.1,0)] {
            let evaluate=|batched:bool| {
                device.seed(740195);
                let (mut scorer,head,context,state,step,source)=fixture(&device);
                scorer.mlp.first_dropout.prob=dropout;scorer.mlp.second_dropout.prob=dropout;
                let mut candidates=Vec::new();let mut targets=Vec::new();let mut round_inputs=Vec::new();
                let mut host_weights=Vec::new();let mut owners=Vec::new();let mut weights=Vec::new();
                for round in 0..3 {
                    let mut step=step.clone();
                    step.hidden=(step.hidden+round as f64*0.03).inner().autodiff().require_grad();
                    round_inputs.push(step.hidden.clone());
                    let candidate=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
                    let gold=vec![BoundaryGold::None;candidate.owners.len()];
                    let round_weights=candidate.owners.iter().enumerate().map(|(role,owner)| {
                        if round==missing_round||(round==0&&owner.row==1)||(round==2&&owner.document==0&&owner.row==0)||role==3 {0.0}
                        else if role%2==0 {0.5}else{1.0}
                    }).collect::<Vec<_>>();
                    let target=BoundaryTargets::new(&candidate,&gold,&round_weights,&device).unwrap();
                    for (&full,&known) in candidate.scored_roles.iter().zip(&target.score_gradients) {
                        if known {let owner=candidate.owners[full];owners.push((round,owner.row,owner.document));weights.push(round_weights[full]);}
                    }
                    candidates.push(candidate);targets.push(target);host_weights.push(round_weights);
                }
                assert_eq!(targets[missing_round].count,0,"a fully missing round still consumes its original prediction dropout");
                let projection=scorer.prepare_source_projection(&candidates,true).unwrap();
                let (logits,loss)=if batched {
                    let logits=scorer.supervised_round_logits(&candidates,&targets,Some(&projection));
                    let reduction=DocumentRoundReduction::new(&owners,&weights,&device);
                    let loss=reduction.mean_sum(BoundaryTargets::round_row_losses(&targets,logits.clone()));
                    (logits,loss)
                }else{
                    let mut known=Vec::new();let mut documents=BTreeMap::<(usize,usize),(Tensor<1>,usize)>::new();
                    for round in 0..3 {
                        let candidate=&candidates[round];
                        let logits=scorer.forward_logits(candidate,&targets[round].score_gradients,Some(&projection));
                        if targets[round].count>0 {known.push(logits.clone().select(0,targets[round].rows.clone()));}
                        let gold=vec![BoundaryGold::None;candidate.owners.len()];
                        let live=candidate.scored_roles.iter().zip(&targets[round].score_gradients).filter_map(|(&full,&known)| {
                            let owner=candidate.owners[full];known.then_some((owner.row,owner.document))
                        }).collect::<std::collections::BTreeSet<_>>();
                        for document in live {
                            let weights=candidate.owners.iter().zip(&host_weights[round]).map(|(owner,&weight)|
                                if (owner.row,owner.document)==document {weight}else{0.0}).collect::<Vec<_>>();
                            let target=BoundaryTargets::new(candidate,&gold,&weights,&device).unwrap();
                            let entry=documents.entry(document).or_insert_with(||(Tensor::zeros([1],&device),0));
                            entry.0=entry.0.clone()+target.loss_logits(&logits);entry.1+=1;
                        }
                    }
                    (Tensor::cat(known,0),documents.into_values().fold(Tensor::zeros([1],&device),|sum,(loss,count)|sum+loss/count as f64))
                };
                let next=host_float(&Tensor::<1>::random([23],Distribution::Uniform(0.0,1.0),&device));
                let gradients=loss.clone().backward();let mut collected=Collect {gradients:&gradients,values:Vec::new()};
                scorer.visit(&mut collected);
                let inputs=std::iter::once(source.grad(&gradients).map(|value|host_float(&value)))
                    .chain(round_inputs.iter().map(|input|input.grad(&gradients).map(|value|host_float(&value)))).collect::<Vec<_>>();
                (host_float(&logits),host_float(&loss)[0],next,collected.values,inputs)
            };
            let expected=evaluate(false);let actual=evaluate(true);
            assert_eq!(actual.2,expected.2,"prediction-only and padded-role draw consumption must remain exact");
            assert!((actual.1-expected.1).abs()<=3e-5+2e-4*expected.1.abs());
            for (&actual,&expected) in actual.0.iter().zip(&expected.0) {
                if expected.is_finite() {assert!(actual.is_finite()&&(actual-expected).abs()<=3e-5+3e-4*expected.abs());}
                else {assert_eq!(actual,expected);}
            }
            for (index,(actual,expected)) in actual.3.iter().chain(&actual.4).zip(expected.3.iter().chain(&expected.4)).enumerate() {
                assert_eq!(actual.is_some(),expected.is_some(),"retained gradient presence {index}, dropout={dropout}, missing_round={missing_round}");
                if let (Some(actual),Some(expected))=(actual,expected) {
                    assert_eq!(actual.len(),expected.len());
                    for (&actual,&expected) in actual.iter().zip(expected) {
                        assert!(actual.is_finite()&&(actual-expected).abs()<=8e-5+1e-3*expected.abs(),"{actual} != {expected}");
                    }
                }
            }
        }
    }

    #[test]
    fn boundary_source_projection_reuse_matches_three_round_values_gradients_and_dropout_cpu() {
        if isolated_rng_test(concat!(module_path!(),"::boundary_source_projection_reuse_matches_three_round_values_gradients_and_dropout_cpu")) {return;}
        use burn::module::{ModuleVisitor,Param};
        struct InitializeParameters;
        impl ModuleVisitor for InitializeParameters {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {let _=param.val();}
        }
        struct ParameterGradients<'a> {gradients:&'a burn::tensor::Gradients,values:Vec<Option<Vec<f32>>>}
        impl ModuleVisitor for ParameterGradients<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                self.values.push(param.val().grad(self.gradients).map(|value|host_float(&value)));
            }
        }
        let device=Device::ndarray().autodiff();
        let scorer=BoundaryPairScorer::new(4,&device);scorer.visit(&mut InitializeParameters);
        let head=PointerHead::new(4,&device);let _=head.none.val();
        let layout=DocumentLayout::packed(vec![vec![12],vec![]],16);
        let plan=SlotPlan::queries(&layout,&[vec![2],vec![]]).unwrap().with_slot_padding(4);
        let offsets=(0..12).map(|token|(token,token+1)).collect::<Vec<_>>();
        let documents=[SourcePointerDocument{row:0,document:0,first_token:0,text:"abcdefghijkl",token_offsets:&offsets}];
        let policies=[
            [[true;3];3],
            [[true,false,true],[false;3],[false,true,false]],
            [[false;3];3],
        ];
        let close=|name:&str,actual:&[f32],expected:&[f32],absolute:f32,relative:f32| {
            assert_eq!(actual.len(),expected.len(),"{name} shape");
            for (index,(&actual,&expected)) in actual.iter().zip(expected).enumerate() {
                if actual.is_finite()&&expected.is_finite() {
                    assert!((actual-expected).abs()<=absolute+relative*expected.abs(),"{name}[{index}]: {actual} != {expected}");
                }else{assert_eq!(actual,expected,"{name}[{index}]");}
            }
        };
        for policy in policies {
            let evaluate=|reuse:bool| {
                // Physical padding and the empty row are deliberately dirty before context selection.
                let source=float((0..128).map(|index|if index/64==0&&index%64/4<12 {
                    ((index%37) as f32-17.0)/43.0
                }else{f32::NAN}).collect(),[2,16,4],&device).require_grad();
                let context=SourcePointerContext::new(&plan,source.clone(),&documents,head.none.val()).unwrap();
                let mut observed=vec![[None;4];8];
                observed[0][0]=Some(PointerEndpoint{token:0,byte_offset:0});
                observed[0][1]=Some(PointerEndpoint{token:0,byte_offset:1});
                let state=PointerState::initial(&context,&observed).unwrap();
                let mut hidden_inputs=Vec::new();let mut byte_inputs=Vec::new();let mut token_inputs=Vec::new();
                let mut rounds=Vec::new();
                let prepare_round=|round:usize,hidden_inputs:&mut Vec<Tensor<3>>,byte_inputs:&mut Vec<[Tensor<3>;4]>,
                    token_inputs:&mut Vec<[Tensor<3>;4]>| {
                    let hidden=float((0..32).map(|index|((index%19) as f32-8.0+round as f32)/31.0).collect(),
                        [2,4,4],&device).require_grad();
                    let tokens=std::array::from_fn(|field|float((0..136).map(|index| {
                        let token=index%17;let query=index/17%4;
                        4.0-((token+round*4+query+field)%12) as f32/3.0
                    }).collect(),[2,4,17],&device).require_grad());
                    let bytes=std::array::from_fn(|field| {
                        let values=if field%2==0 {vec![0.0,32.0,0.0,0.0]}else{vec![32.0,0.0,0.0,0.0]};
                        float(values,[1,1,4],&device).expand([2,4,4]).inner().autodiff().require_grad()
                    });
                    let step=PointerStepOutput {hidden:hidden.clone(),pointers:PointerLogits {
                        token:std::array::from_fn(|field|tokens[field].clone().mask_fill(context.outside.clone(),f32::NEG_INFINITY)),
                        byte:std::array::from_fn(|_|Tensor::zeros([2,4,2],&device)),byte_queries:bytes.clone(),
                    },annotations:StepOutput {relation:Tensor::zeros([2,4,3],&device),
                        evidence_start:Tensor::zeros([2,4,16],&device),evidence_end:Tensor::zeros([2,4,16],&device)}};
                    let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
                    assert_eq!(candidates.scored_roles,vec![1,2,3],"fixed roles and compact-row padding must be exercised");
                    assert_eq!(candidates.source.dims(),[32,4],"round candidates keep raw source handles without a padded copy");
                    hidden_inputs.push(hidden);byte_inputs.push(bytes);token_inputs.push(tokens);
                    candidates
                };
                device.seed(621350);
                if reuse {for round in 0..3 {rounds.push(prepare_round(round,&mut hidden_inputs,&mut byte_inputs,&mut token_inputs));}}
                let projection=if reuse {scorer.prepare_source_projection(&rounds,policy.iter().flatten().any(|&value|value))}else{None};
                let mut outputs=Vec::new();let mut decisions=Vec::new();let mut loss=Tensor::zeros([1],&device);
                for round in 0..3 {
                    if !reuse {rounds.push(prepare_round(round,&mut hidden_inputs,&mut byte_inputs,&mut token_inputs));}
                    let candidates=&rounds[round];
                    let output=match &projection {
                        Some(source)=>scorer.forward_with_source_projection(candidates,&policy[round],source),
                        None=>scorer.forward(candidates,&policy[round]),
                    };
                    outputs.push(vec![host_float(&output.logits),host_float(&output.probabilities),
                        host_float(&output.selected_span_features),host_float(&output.selected_byte_probability),
                        host_float(&output.selected_byte_entropies),host_float(&output.entropies)]);
                    decisions.push((host_int(&output.selected_indices),output.chosen.clone(),output.chosen_tokens.clone()));
                    let outside=boolean(candidates.valid.iter().flat_map(|row|row.iter().map(|&valid|!valid)).collect(),[3,65],&device);
                    let upstream=float((0..195).map(|index|((index%23) as f32-10.0)/71.0).collect(),[3,65],&device);
                    loss=loss+(output.logits.mask_fill(outside,0.0)*upstream).sum()
                        +output.selected_span_features.sum()*0.03+output.selected_byte_probability.sum()*0.07
                        +candidates.query.clone().square().sum()*0.01;
                }
                assert_ne!(rounds[0].tokens,rounds[1].tokens,"round-dependent candidate sets must not be reused");
                let next_rng=host_float(&Tensor::<1>::random([17],Distribution::Uniform(0.0,1.0),&device));
                let gradients=loss.backward();
                let mut parameter_gradients=ParameterGradients {gradients:&gradients,values:Vec::new()};
                scorer.visit(&mut parameter_gradients);
                if !policy.iter().flatten().any(|&value|value) {
                    assert!(parameter_gradients.values.iter().all(Option::is_none),"prediction-only rounds must not train scorer parameters");
                }else{
                    assert!(parameter_gradients.values.iter().flatten().flatten().any(|value|value.abs()>1e-8),
                        "supervised rounds must retain their parameter gradients");
                }
                let mut input_gradients=vec![source.grad(&gradients).map(|value|host_float(&value))];
                for hidden in hidden_inputs {input_gradients.push(hidden.grad(&gradients).map(|value|host_float(&value)));}
                for bytes in byte_inputs {for value in bytes {input_gradients.push(value.grad(&gradients).map(|value|host_float(&value)));}}
                for tokens in token_inputs {for value in tokens {input_gradients.push(value.grad(&gradients).map(|value|host_float(&value)));}}
                (outputs,decisions,next_rng,parameter_gradients.values,input_gradients)
            };
            let expected=evaluate(false);let actual=evaluate(true);
            assert_eq!(actual.1,expected.1,"selected options, raw spans and endpoint tokens must remain unchanged");
            assert_eq!(actual.2,expected.2,"three-round reuse must preserve dropout masks and RNG consumption");
            for (round,(actual,expected)) in actual.0.iter().zip(&expected.0).enumerate() {
                for (field,(actual,expected)) in actual.iter().zip(expected).enumerate() {
                    close(&format!("round {round} output {field}"),actual,expected,3e-5,3e-4);
                }
            }
            for (kind,(actual,expected)) in [(&actual.3,&expected.3),(&actual.4,&expected.4)].into_iter().enumerate() {
                for (index,(actual,expected)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(actual.is_some(),expected.is_some(),"gradient presence {kind}/{index}");
                    if let (Some(actual),Some(expected))=(actual,expected) {
                        assert!(actual.iter().chain(expected).all(|value|value.is_finite()),"finite gradients {kind}/{index}");
                        close(&format!("gradient {kind}/{index}"),actual,expected,2e-4,7e-4);
                    }
                }
            }
        }
    }

    fn legacy_compare_options(scorer:&BoundaryPairScorer,first:Tensor<2>,outside:Tensor<2,Bool>)->Tensor<2> {
        let rows=outside.dims()[0];
        let hidden=scorer.mlp.forward_from_first_linear(first).reshape([rows,65,512])
            .mask_fill(outside.clone().unsqueeze_dim::<3>(2),0.0);
        let split=|value:Tensor<3>|value.reshape([rows,65,4,128]).swap_dims(1,2);
        let q=split(scorer.attention_query.forward(hidden.clone()));
        let k=split(scorer.attention_key.forward(hidden.clone()));
        let v=split(scorer.attention_value.forward(hidden.clone()));
        let attention=softmax((q.matmul(k.swap_dims(2,3))/(128.0f64).sqrt())
            .mask_fill(attention_outside_mask(outside.clone()),f32::NEG_INFINITY),3);
        let compared=scorer.attention_norm.forward(hidden+scorer.attention_output.forward(
            attention.matmul(v).swap_dims(1,2).reshape([rows,65,512])))
            .mask_fill(outside.clone().unsqueeze_dim::<3>(2),0.0);
        scorer.score_projection.forward(compared).reshape([rows,65]).mask_fill(outside,f32::NEG_INFINITY)
    }

    fn same_float_bits(name:&str,actual:&[f32],expected:&[f32]) {
        assert_eq!(actual.len(),expected.len(),"{name} shape");
        for (index,(actual,expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual.to_bits(),expected.to_bits(),"{name}[{index}]: {actual} != {expected}");
        }
    }

    // Identical FP32 rule/scales to relations::precision_projection_reference (PLAN §8.1).
    fn projection_reference_close(name:&str,actual:&[f32],reference:&[f64],scale:f64) {
        assert_eq!(actual.len(),reference.len(),"{name} shape");
        let rms=(reference.iter().map(|value|value*value).sum::<f64>()/reference.len().max(1) as f64).sqrt();
        let atol=1e-5*rms.max(scale);let rtol=1e-4;
        let mut max_abs=0.0f64;let mut max_rel=0.0f64;let mut max_ratio=0.0f64;
        for (index,(&actual,&reference)) in actual.iter().zip(reference).enumerate() {
            let actual=f64::from(actual);let error=(actual-reference).abs();
            assert!(actual.is_finite()&&reference.is_finite(),"{name}[{index}] must be finite");
            max_abs=max_abs.max(error);
            if reference.abs()>atol {max_rel=max_rel.max(error/reference.abs());}
            let tolerance=atol+rtol*reference.abs();
            max_ratio=max_ratio.max(if tolerance==0.0 {error}else{error/tolerance});
            assert!(error<=tolerance,"{name}[{index}]: actual={actual}, reference={reference}, tolerance={tolerance}");
        }
        eprintln!("{name}: max_abs={max_abs:.6e}, max_rel={max_rel:.6e}, max_tolerance_ratio={max_ratio:.6e}");
    }

    fn row_linear_f64_case(name:&str,layer:&Linear,device:&Device) {
        let [input,output]=layer.weight.dims();let roles=64;let options=65;let rows=roles*options;
        assert_eq!(input,512);
        let channels=[0,63,64,127,128,255,256,511];
        let columns=if output==1 {vec![0]}else{channels.to_vec()};
        // Sparse operands let a plain f64 oracle cover every output/input/parameter adjoint
        // at the actual 64x65x512 execution shape without a second dense tensor backend.
        let mut x=vec![0.0;rows*input];let mut g=vec![0.0;rows*output];
        for row in 0..rows {
            let role=row/options;let option=row%options;
            if role>=62||(option!=64&&option%7>role%4) {continue;}
            for &channel in &channels {x[row*input+channel]=((row*7+channel*13)%101) as f32/53.0-0.9;}
            for &column in &columns {g[row*output+column]=((row*11+column*3)%97) as f32/103.0-0.4;}
        }
        let weight=host_float(&layer.weight.val());let bias=layer.bias.as_ref().map(|bias|host_float(&bias.val()));
        let reference=(0..rows*output).map(|index| {
            let row=index/output;let column=index%output;
            channels.iter().map(|&channel|f64::from(x[row*input+channel])*f64::from(weight[channel*output+column])).sum::<f64>()
                +bias.as_ref().map_or(0.0,|bias|f64::from(bias[column]))
        }).collect::<Vec<_>>();
        let dx=(0..rows*input).map(|index| {
            let row=index/input;let channel=index%input;
            columns.iter().map(|&column|f64::from(g[row*output+column])*f64::from(weight[channel*output+column])).sum()
        }).collect::<Vec<f64>>();
        let mut dw=vec![0.0;input*output];let mut db=vec![0.0;output];
        for &column in &columns {
            db[column]=(0..rows).map(|row|f64::from(g[row*output+column])).sum();
            for &channel in &channels {
                dw[channel*output+column]=(0..rows).map(|row|f64::from(x[row*input+channel])*f64::from(g[row*output+column])).sum();
            }
        }
        let evaluate=|folded:bool| {
            let source=float(x.clone(),[roles,options,input],device).require_grad();
            let upstream=float(g.clone(),[roles,options,output],device);
            let result=if folded {row_linear(layer,source.clone())}else{layer.forward(source.clone())};
            let values=host_float(&result);let gradients=(result*upstream).sum().backward();
            [values,host_float(&source.grad(&gradients).unwrap()),
                host_float(&layer.weight.val().grad(&gradients).unwrap()),
                host_float(&layer.bias.as_ref().unwrap().val().grad(&gradients).unwrap())]
        };
        let old=evaluate(false);let new=evaluate(true);
        for (field,((old,new),reference)) in old.iter().zip(&new).zip([reference,dx,dw,db]).enumerate() {
            let scale=if field==0 {1.0}else{0.0};
            if field!=2 {same_float_bits(&format!("{name} unchanged reduction {field}"),new,old);}
            projection_reference_close(&format!("{name} old {field}"),old,&reference,scale);
            projection_reference_close(&format!("{name} new {field}"),new,&reference,scale);
            projection_reference_close(&format!("{name} old-new {field}"),new,
                &old.iter().copied().map(f64::from).collect::<Vec<_>>(),scale);
        }
    }

    #[test]
    fn boundary_row_linears_match_broadcast_values_gradients_decisions_and_rng_cpu() {
        if isolated_rng_test(concat!(module_path!(),"::boundary_row_linears_match_broadcast_values_gradients_decisions_and_rng_cpu")) {return;}
        use burn::module::{ModuleVisitor,Param};
        struct InitializeParameters;
        impl ModuleVisitor for InitializeParameters {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {let _=param.val();}
        }
        struct ParameterGradients<'a> {gradients:&'a burn::tensor::Gradients,values:Vec<Option<Vec<f32>>>}
        impl ModuleVisitor for ParameterGradients<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                self.values.push(param.val().grad(self.gradients).map(|value|host_float(&value)));
            }
        }
        let device=Device::ndarray().autodiff();device.seed(548077);
        let scorer=BoundaryPairScorer::new(4,&device);
        scorer.visit(&mut InitializeParameters);
        for (name,layer) in [("query",&scorer.attention_query),("key",&scorer.attention_key),
            ("value",&scorer.attention_value),("output",&scorer.attention_output),("score",&scorer.score_projection)] {
            row_linear_f64_case(name,layer,&device);
        }
        // Sixty-two document roles plus execution padding. At 64 rows the backend's
        // shape policy keeps the old broadcast path, unlike smaller CPU fixtures.
        let rows=64;let outside=boolean((0..rows*65).map(|index| {
            let role=index/65;let option=index%65;
            option!=64&&(role>=62||option%7>role%4)
        }).collect(),[rows,65],&device);
        let evaluate=|folded:bool| {
            let first=float((0..rows*65*512).map(|index|((index*13%107) as f32-51.0)/97.0).collect(),
                [rows*65,512],&device).require_grad();
            device.seed(420817);
            let before=burn::backend::autodiff::profile::registration_counts();
            let logits=if folded {scorer.compare_options(first.clone(),outside.clone()).0}
                else{legacy_compare_options(&scorer,first.clone(),outside.clone())};
            let after=burn::backend::autodiff::profile::registration_counts();
            let values=host_float(&logits);let decisions=host_int(&logits.clone().argmax(1));
            let rng=host_float(&Tensor::<1>::random([17],Distribution::Uniform(0.0,1.0),&device));
            let loss=log_softmax(logits,1).slice([0..62,64..65]).sum().neg();
            let loss_value=host_float(&loss);let gradients=loss.backward();
            let mut parameters=ParameterGradients {gradients:&gradients,values:Vec::new()};
            scorer.visit(&mut parameters);
            (values,decisions,rng,loss_value,host_float(&first.grad(&gradients).unwrap()),parameters.values,
                (after.0-before.0,after.1-before.1))
        };
        let old=evaluate(false);let new=evaluate(true);
        same_float_bits("CPU logits",&new.0,&old.0);
        assert_eq!(new.1,old.1,"option decisions");same_float_bits("both dropout draws",&new.2,&old.2);
        same_float_bits("union-event loss",&new.3,&old.3);
        same_float_bits("input gradients",&new.4,&old.4);
        for (index,(new,old)) in new.5.iter().zip(&old.5).enumerate() {
            assert_eq!(new.is_some(),old.is_some(),"parameter gradient presence {index}");
            if let (Some(new),Some(old))=(new,old) {
                projection_reference_close(&format!("dense scorer parameter gradient old-new {index}"),new,
                    &old.iter().copied().map(f64::from).collect::<Vec<_>>(),0.0);
            }
        }
        eprintln!("boundary row-linear registrations/new steps: broadcast={:?} flattened={:?}",old.6,new.6);
    }

    #[test]
    fn boundary_logits_only_preserves_multidocument_loss_gradients_and_rng_cpu() {
        if isolated_rng_test(concat!(module_path!(),"::boundary_logits_only_preserves_multidocument_loss_gradients_and_rng_cpu")) {return;}
        use burn::module::{ModuleVisitor,Param};
        struct InitializeParameters;
        impl ModuleVisitor for InitializeParameters {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {let _=param.val();}
        }
        let device=Device::ndarray().autodiff();device.seed(621895);
        let scorer=BoundaryPairScorer::new(4,&device);
        scorer.visit(&mut InitializeParameters);
        let evaluate=|logits_only:bool| {
            // Rebuild the complete source/query/conditional-byte graph for each backward.
            device.seed(721499);
            let (_,head,context,state,step,source)=fixture(&device);
            let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
            let gold=vec![BoundaryGold::None,BoundaryGold::Unknown,BoundaryGold::None,
                BoundaryGold::Unknown,BoundaryGold::None,BoundaryGold::Unknown];
            let targets=BoundaryTargets::new(&candidates,&gold,&[1.0;6],&device).unwrap();
            device.seed(832510);
            let before=burn::backend::autodiff::profile::registration_counts();
            let logits=if logits_only {scorer.forward_logits(&candidates,&targets.score_gradients,None)}
                else{scorer.forward(&candidates,&targets.score_gradients).logits};
            let loss=targets.loss_logits(&logits);let values=host_float(&logits);let loss_value=host_float(&loss);
            let after=burn::backend::autodiff::profile::registration_counts();
            let rng=host_float(&Tensor::<1>::random([17],Distribution::Uniform(0.0,1.0),&device));
            let gradients=loss.backward();
            (values,loss_value,rng,vec![
                host_float(&source.grad(&gradients).unwrap()),host_float(&step.hidden.grad(&gradients).unwrap()),
                host_float(&scorer.attention_query.weight.val().grad(&gradients).unwrap()),
                host_float(&scorer.mlp.first.weight.val().grad(&gradients).unwrap())],
                (after.0-before.0,after.1-before.1))
        };
        let full=evaluate(false);let logits=evaluate(true);
        same_float_bits("logits-only logits",&logits.0,&full.0);
        same_float_bits("logits-only loss",&logits.1,&full.1);
        same_float_bits("logits-only dropout RNG",&logits.2,&full.2);
        for (field,(actual,expected)) in logits.3.iter().zip(&full.3).enumerate() {
            same_float_bits(&format!("logits-only gradient {field}"),actual,expected);
        }
        eprintln!("boundary logits-only registrations/new steps: full={:?} logits={:?}",full.4,logits.4);
    }

    #[test]
    fn boundary_host_observations_and_packed_commitments_preserve_candidate_decisions_cpu() {
        let device=Device::ndarray().autodiff();
        let (scorer,head,context,state,step,_)=fixture(&device);
        let mut commit=CommitState::empty(3,4,&device);let conditional=factorized_log_marginals(&step);
        let mut known=vec![false;3*4*5];known[1]=true;known[2]=true;
        let mut values=vec![0;3*4*5];values[1]=1;values[2]=1;
        let mut bytes=vec![0;3*4*4];bytes[1]=2;
        let mut statistics=vec![0.0;3*4*COMMIT_STATISTICS];
        for field in 0..2 {
            statistics[field*ENDPOINT_STATISTICS]=0.75;
            statistics[field*ENDPOINT_STATISTICS+3]=0.1;
            statistics[field*ENDPOINT_STATISTICS+4]=0.9;
            statistics[field*ENDPOINT_STATISTICS+6]=0.2;
        }
        commit.known=boolean(known,[3,4,5],&device);commit.values=int(values,[3,4,5],&device);
        commit.bytes=int(bytes,[3,4,4],&device);commit.statistics=float(statistics,[3,4,COMMIT_STATISTICS],&device);
        let a=scorer.candidates(&head,&context,&state,&step,&conditional,Some(&commit));
        let b=scorer.candidates_unobserved(&head,&context,&state,&step,&conditional,Some(&commit));
        assert_eq!(a.owners,b.owners);assert_eq!(a.scored_roles,b.scored_roles);
        assert_eq!(a.spans,b.spans);assert_eq!(a.tokens,b.tokens);assert_eq!(a.valid,b.valid);
        assert_eq!(b.spans[0][0],Some((1,3)),"packed endpoint values and bytes preserve the committed span");
        assert!(b.valid[0][0]&&b.valid[0][64]);assert!(b.valid[0][1..64].iter().all(|&valid|!valid));
        assert_eq!(host_float(&a.token_logp),host_float(&b.token_logp));
        assert_eq!(host_float(&a.byte_probability),host_float(&b.byte_probability));
        let snapshot=b.commit_snapshot().expect("source commitment snapshot");
        assert_eq!(snapshot.known,host_int(&commit.known.clone().int()));
        assert_eq!(snapshot.values,host_int(&commit.values));
        assert_eq!(snapshot.bytes,host_int(&commit.bytes));
        assert_eq!(snapshot.statistics,host_float(&commit.statistics));
        let point=|token,byte_offset|Some(PointerEndpoint{token,byte_offset});
        let mut observations=vec![[None;4];12];
        observations[0]=[point(0,0),point(0,1),point(8,0),point(8,0)];
        observations[1]=[point(3,0),point(3,1),point(4,0),point(4,1)];
        observations[4]=[point(0,0),point(0,2),point(1,0),point(1,1)];
        let state=PointerState::initial(&context,&observations).unwrap();
        let a=BoundaryCandidates::fixed(&context,&state,&step).fixed_output();
        let b=BoundaryCandidates::fixed_with_observations(&context,&state,&step,&observations).fixed_output();
        assert_eq!(a.chosen,b.chosen);assert_eq!(a.chosen_tokens,b.chosen_tokens);
        assert_eq!(host_float(&a.selected_span_features),host_float(&b.selected_span_features));
        assert_eq!(host_int(&a.selected_byte_offsets),host_int(&b.selected_byte_offsets));
    }

    fn conditional_candidate_case(device:&Device) {
        let (scorer,head,context,state,mut step,_)=fixture(device);
        let joint=std::array::from_fn(|_|log_softmax(float((0..108).map(|index|(index%9) as f32).collect(),
            [3,4,9],device).mask_fill(context.outside.clone(),f32::NEG_INFINITY),2));
        // Raw logits are deliberately unusable: candidate ranks and probabilities must use only
        // the supplied circuit conditionals, while conditional bytes still use the real query.
        for field in &mut step.pointers.token {*field=Tensor::full([3,4,9],f32::NAN,device);}
        let candidates=scorer.candidates(&head,&context,&state,&step,&joint,None);
        let tokens=host_int(&candidates.token_indices);
        assert_eq!(tokens[0],2,"the joint top start must win over the raw head's earlier ordering");
        assert_eq!(tokens[1],2,"the joint top end must win over the raw head's earlier ordering");
        for field in 0..4 {
            assert_eq!(host_float(&candidates.token_probabilities[field]),
                host_float(&softmax(joint[field].clone(),2).mask_fill(context.query_missing.clone(),0.0)));
        }
        let scored=candidates.scored_roles.len();let mut scores=vec![f32::NEG_INFINITY;scored*65];
        for row in 0..scored {scores[row*65+64]=0.0;}
        let selected=candidates.valid[0][..64].iter().position(|&valid|valid).expect("a legal source span");
        scores[selected]=1.0;
        let output=candidates.output(float(scores,[scored,65],device));
        assert_eq!(output.chosen_tokens[0],[tokens[2*selected] as usize,tokens[2*selected+1] as usize],
            "selected exact circuit tokens must reach relation conditioning");
        assert!(host_float(&output.probabilities).iter().all(|value|value.is_finite()));
        // A singleton conditional can acquire a small common log-normalization error from
        // circuit messages. Normalizing over legal positions must recover exact one-hot features.
        let mut singleton=vec![f32::NEG_INFINITY;3*4*9];let mut expected=vec![0.0f32;3*4*9];
        for (row,queries) in context.slot_documents.iter().enumerate() {
            for (query,document) in queries.iter().enumerate() {
                let token=document.map_or(context.none,|document|context.document_ranges[row][document].1);
                singleton[(row*4+query)*9+token]=-2.3841858e-7;
                if document.is_some() {expected[(row*4+query)*9+token]=1.0;}
            }
        }
        let singleton=std::array::from_fn(|_|float(singleton.clone(),[3,4,9],device));
        let candidates=scorer.candidates(&head,&context,&state,&step,&singleton,None);
        for probability in &candidates.token_probabilities {
            assert_eq!(host_float(probability),expected,"computed singleton support must be exactly one-hot");
            assert_eq!(host_float(&probability_entropy(probability.clone().reshape([12,9]))),vec![0.0;12],
                "singleton and padded token rows must have exactly zero entropy");
        }
    }

    #[test]
    fn zero_mass_boundary_conditionals_stay_absent_with_finite_gradients_cpu() {
        use crate::joint_circuit::{CircuitEvidence,JointCircuitConfig};
        let device=Device::ndarray().autodiff();
        let (scorer,head,context,mut state,mut step,source)=fixture(&device);
        state.token=state.token.map(Tensor::require_grad);
        let mut absent=vec![false;3*4*9];absent[1]=true;
        step.pointers.token[0]=step.pointers.token[0].clone().mask_fill(
            boolean(absent,[3,4,9],&device),f32::NEG_INFINITY);
        let model=JointCircuitConfig::new(4,3).with_states(2).init(&device);
        let tables=model.endpoint_tables(&context);
        let valid=float(vec![1.0,1.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[3,4],&device);
        let mut known=vec![false;3*4*5];known[1]=true;
        let mut values=vec![0;known.len()];values[1]=1;
        let evidence=CircuitEvidence::from_host(values,known,3,4,&device);
        let circuit=model.call(step.hidden.clone(),step.annotations.relation.clone(),&step.pointers.token,&tables,&valid,&evidence);
        let (_,conditional)=circuit.conditional_log_marginals(&evidence,true);
        assert!(host_float(&conditional[1].clone().slice([0..1,0..1])).iter().all(|&value|value==f32::NEG_INFINITY));
        let candidates=scorer.candidates(&head,&context,&state,&step,&conditional,None);
        let mut loss=Tensor::zeros([1],&device);
        for field in 0..4 {
            let actual=&candidates.token_probabilities[field];
            assert!(host_float(actual).iter().all(|value|value.is_finite()));
            if field>0 {assert_eq!(host_float(&actual.clone().slice([0..1,0..1])),vec![0.0;9],
                "undefined conditionals cannot reuse a previous distribution");}
            assert_eq!(host_float(&actual.clone().slice([0..1,1..2])),
                host_float(&softmax(conditional[field].clone().slice([0..1,1..2]),2)),
                "positive-mass candidate rows must remain bit-identical");
            loss=loss+actual.clone().slice([0..1,0..2,0..1]).sum();
        }
        let output=scorer.forward(&candidates,&vec![true;candidates.scored_roles.len()]);
        assert!(host_float(&output.probabilities).iter().all(|value|value.is_finite()));
        assert!(host_float(&output.selected_span_features).iter().all(|value|value.is_finite()));
        let gradients=(loss+output.probabilities.slice([0..candidates.scored_roles.len(),64..65]).sum()).backward();
        for gradient in [host_float(&source.grad(&gradients).unwrap()),host_float(&step.hidden.grad(&gradients).unwrap()),
            host_float(&model.relation_table.val().grad(&gradients).unwrap()),
            host_float(&scorer.score_projection.weight.val().grad(&gradients).unwrap())] {
            assert!(gradient.iter().all(|value|value.is_finite()));
        }
        for field in 1..4 {if let Some(gradient)=state.token[field].grad(&gradients) {
            assert!(host_float(&gradient).iter().all(|&value|value==0.0));
        }}
    }

    #[test]
    fn exp004_boundary_candidates_use_joint_conditionals_and_preserve_selected_tokens_cpu() {
        conditional_candidate_case(&Device::ndarray().autodiff());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_boundary_candidates_use_joint_conditionals_and_preserve_selected_tokens_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        conditional_candidate_case(&dre_core::gpu_device().autodiff());
    }


    #[test]
    fn exp004_boundary_candidates_order_utf8_document_masks_and_fixed_spans_cpu() {
        let device=Device::ndarray().autodiff();
        let (scorer,head,context,_,mut step,_)=fixture(&device);
        let mut observed=vec![[None;4];12];
        observed[0][0]=Some(PointerEndpoint{token:1,byte_offset:0});
        observed[0][1]=Some(PointerEndpoint{token:1,byte_offset:2});
        observed[0][2]=Some(PointerEndpoint{token:8,byte_offset:0});
        observed[0][3]=Some(PointerEndpoint{token:8,byte_offset:0});
        let state=PointerState::initial(&context,&observed).unwrap();
        // Observed rows must be removed before either token softmax or conditional-byte scoring.
        for field in 0..4 {
            step.pointers.token[field]=step.pointers.token[field].clone()
                .slice_assign([0..1,0..1,0..9],Tensor::full([1,1,9],f32::NAN,&device));
            step.pointers.byte_queries[field]=step.pointers.byte_queries[field].clone()
                .slice_assign([0..1,0..1,0..4],Tensor::full([1,1,4],f32::NAN,&device));
        }
        let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        assert_eq!(host_float(&candidates.field_observed),host_float(&state.observed));
        assert_eq!(candidates.owners,vec![
            BoundaryOwner{row:0,query:0,role:BoundaryRole::Subject,document:0},
            BoundaryOwner{row:0,query:0,role:BoundaryRole::Object,document:0},
            BoundaryOwner{row:0,query:1,role:BoundaryRole::Subject,document:1},
            BoundaryOwner{row:0,query:1,role:BoundaryRole::Object,document:1},
            BoundaryOwner{row:1,query:0,role:BoundaryRole::Subject,document:0},
            BoundaryOwner{row:1,query:0,role:BoundaryRole::Object,document:0},
        ]);
        assert_eq!(candidates.scored_roles,vec![2,3,4,5]);
        assert_eq!(candidates.spans.len(),4);
        assert_eq!(host_float(&candidates.token_probabilities[0].clone().slice([0..1,0..1,0..9])),vec![0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]);
        assert_eq!(host_float(&candidates.token_probabilities[2].clone().slice([0..1,0..1,8..9])),vec![1.0]);
        assert_eq!(candidates.fixed[0].as_ref().unwrap().span,Some((1,3)));
        assert_eq!(candidates.fixed[1].as_ref().unwrap().span,None);
        let tokens=host_int(&candidates.token_indices);
        for (role,&full) in candidates.scored_roles.iter().enumerate() {
            let owner=&candidates.owners[full];
            assert!(candidates.valid[role][64]);
            for option in 0..64 {
                let start_rank=option/8;let end_rank=option%8;
                let start=tokens[(role*65+option)*2] as usize;
                let end=tokens[(role*65+option)*2+1] as usize;
                let ranks=if owner.document==0 && owner.row==0 {3} else {2};
                if start_rank>=ranks || end_rank>=ranks {assert!(!candidates.valid[role][option]);}
                if !candidates.valid[role][option] {continue;}
                assert!(start<=end);
                assert_eq!(context.token_offsets[owner.row][start].as_ref().unwrap().document,owner.document);
                assert_eq!(context.token_offsets[owner.row][end].as_ref().unwrap().document,owner.document);
                let (a,z)=candidates.spans[role][option].unwrap();
                let text=match (owner.row,owner.document) {(0,0)=>"AéZ",(0,1)=>"xy",_=>"β!"};
                assert!(text.get(a..z).is_some_and(|span|!span.is_empty()));
            }
        }
        let output=scorer.forward(&candidates,&vec![false;candidates.scored_roles.len()]);
        assert_eq!(output.chosen[0],Some((1,3)));
        assert_eq!(output.chosen[1],None);
        assert_eq!(output.selected_indices.dims(),[4],"fixed roles have no 65-way index");
        assert_eq!(&host_float(&output.selected_probability)[..2],&[1.0,1.0]);
        assert_eq!(&host_float(&output.none_probability)[..2],&[0.0,1.0]);
        assert_eq!(&host_float(&output.selected_byte_probability)[..4],&[1.0;4]);
        assert_eq!(&host_float(&output.entropies)[..2],&[0.0;2]);
        assert!(host_float(&output.probabilities).iter().all(|x|x.is_finite()));
        for (role,row) in host_float(&output.probabilities).chunks(65).enumerate() {
            assert!((row.iter().sum::<f32>()-1.0).abs()<1e-5);
            for (option,&p) in row.iter().enumerate() {if !candidates.valid[role][option] {assert_eq!(p,0.0);}}
        }
    }

    fn gradient_case(device:&Device) {
        let (scorer,head,context,state,step,source)=fixture(device);
        let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        for field in 0..4 {
            assert_eq!(host_float(&candidates.token_probabilities[field]),
                host_float(&softmax(factorized_log_marginals(&step)[field].clone(),2).mask_fill(context.query_missing.clone(),0.0)));
        }
        let gold:Vec<_>=candidates.owners.iter().enumerate().map(|(row,owner)| {
            let span=if owner.row==1 {(0,2)} else {(0,1)};
            assert!(candidates.spans[row][..64].contains(&Some(span)),"first-character gold span must be reachable for {owner:?}");
            BoundaryGold::Spans(vec![span])
        }).collect();
        let targets=BoundaryTargets::new(&candidates,&gold,&vec![1.0;gold.len()],device).unwrap();
        assert_eq!(targets.count,candidates.owners.len(),"every real query role receives a genuine span CE target");
        let output=scorer.forward(&candidates,&targets.score_gradients);
        let loss=targets.loss(&output);
        assert!(host_float(&loss)[0].is_finite());
        let gradients=loss.backward();
        let source_gradient=host_float(&source.grad(&gradients).expect("encoder source gradients"));
        let query_gradient=host_float(&step.hidden.grad(&gradients).expect("actual final query gradients"));
        assert!(source_gradient.iter().all(|x|x.is_finite()));
        assert!(query_gradient.iter().all(|x|x.is_finite()));
        assert!(source_gradient.iter().any(|x|x.abs()>1e-8));
        assert!(query_gradient.iter().any(|x|x.abs()>1e-8));
        assert!(source_gradient[64..].iter().all(|&x|x==0.0),"empty physical row");
        for (row,real_queries) in [(0,2),(1,1),(2,0)] {
            assert!(query_gradient[row*16+real_queries*4..(row+1)*16].iter().all(|&x|x==0.0),"padded query gradient");
        }
        assert!(scorer.attention_query.weight.val().grad(&gradients).is_some());
        assert!(scorer.width_embedding.weight.val().grad(&gradients).is_some());
    }

    #[test]
    fn exp004_boundary_attention_ce_reaches_encoder_and_final_query_with_empty_rows_cpu() {
        gradient_case(&Device::ndarray().autodiff());
    }

    #[test]
    fn exp004_boundary_unknown_outside_top8_marginal_ce_and_gradients_f64_cpu() {
        let device=Device::ndarray().autodiff();
        let (scorer,head,context,state,step,_)=fixture(&device);
        let mut candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        candidates.spans[1]=[None;65];candidates.valid[1]=[false;65];candidates.valid[1][64]=true;
        candidates.spans[0]=[None;65];candidates.valid[0]=[false;65];
        candidates.spans[0][0]=Some((0,1));candidates.spans[0][1]=Some((0,1));
        for option in [0,1,64] {candidates.valid[0][option]=true;}
        let mut gold=vec![BoundaryGold::Unknown;6];
        gold[0]=BoundaryGold::Spans(vec![(0,1)]);
        gold[1]=BoundaryGold::Spans(vec![(1,3)]);
        let targets=BoundaryTargets::new(&candidates,&gold,&[1.0;6],&device).unwrap();
        assert_eq!(targets.count,1);
        let mut data=vec![f32::NAN;6*65];
        data[..65].fill(f32::NEG_INFINITY);
        data[0]=0.3;data[1]=-0.7;data[64]=1.2;
        let leaf=float(data,[6,65],&device).require_grad();
        let mut output=scorer.forward(&candidates,&targets.score_gradients);output.logits=leaf.clone();
        let loss=targets.loss(&output);
        let raw=[0.3f64,-0.7,1.2];let sum=raw.iter().map(|x|x.exp()).sum::<f64>();
        let probabilities=raw.map(|x|x.exp()/sum);
        let event=probabilities[0]+probabilities[1];
        let expected=-event.ln();
        assert!((f64::from(host_float(&loss)[0])-expected).abs()<2e-6);
        let gradients=loss.backward();let actual=host_float(&leaf.grad(&gradients).unwrap());
        for (option,p,target) in [(0,probabilities[0],probabilities[0]/event),(1,probabilities[1],probabilities[1]/event),(64,probabilities[2],0.0)] {
            assert!((f64::from(actual[option])-(p-target)).abs()<2e-6);
        }
        assert!(actual[65..].iter().all(|&x|x==0.0),"unknown rows selected before nonlinear CE");
        let mut none_gold=vec![BoundaryGold::Unknown;6];none_gold[0]=BoundaryGold::None;
        let none_targets=BoundaryTargets::new(&candidates,&none_gold,&[1.0;6],&device).unwrap();
        let none_loss=none_targets.loss(&output);
        assert!((f64::from(host_float(&none_loss)[0])+probabilities[2].ln()).abs()<2e-6);
        let mut concentrated=vec![0.0;6*65];concentrated[..65].fill(f32::NEG_INFINITY);
        concentrated[0]=30.0;concentrated[1]=-30.0;concentrated[64]=-30.0;
        output.logits=float(concentrated,[6,65],&device);
        assert!(host_float(&targets.loss(&output))[0].abs()<1e-6,"one equivalent gold coordinate may carry the whole event");
        output.logits=leaf.clone();
        let unknown=BoundaryTargets::new(&candidates,&vec![BoundaryGold::Unknown;6],&[1.0;6],&device).unwrap();
        let loss=unknown.loss(&output);assert_eq!(host_float(&loss),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();
        let gradients=(loss+anchor.clone()).backward();
        assert!(leaf.grad(&gradients).is_none(),"entirely unknown heads are absent from optimizer gradients");
        assert_eq!(host_float(&anchor.grad(&gradients).unwrap()),vec![1.0]);
    }

    #[test]
    fn exp004_boundary_role_padding_preserves_values_and_gradients_cpu() {
        use burn::nn::DropoutConfig;
        let device=Device::ndarray().autodiff();
        let mut scorer=BoundaryPairScorer::new(4,&device);
        scorer.mlp.first_dropout=DropoutConfig::new(0.0).init();
        scorer.mlp.second_dropout=DropoutConfig::new(0.0).init();
        let width=4*4+WIDTH_FEATURES+5;
        let data:Vec<_>=(0..3*65*width).map(|i|((i%97) as f32-41.5)/53.0).collect();
        let input=float(data.clone(),[3*65,width],&device).require_grad();
        let mut padded_data=data;
        padded_data.extend(vec![23.5;65*width]);
        let padded=float(padded_data,[4*65,width],&device).require_grad();
        let mut outside:Vec<_>=(0..3*65).map(|i|!matches!(i%65,0|1|64)).collect();
        let (scores,features)=scorer.compare_options(scorer.mlp.first.forward(input.clone()),boolean(outside.clone(),[3,65],&device));
        outside.extend((0..65).map(|option|option!=64));
        let (padded_scores,padded_features)=scorer.compare_options(scorer.mlp.first.forward(padded.clone()),boolean(outside,[4,65],&device));
        let padded_scores=padded_scores.slice([0..3,0..65]);
        let close=|left:Vec<f32>,right:Vec<f32>| {
            assert_eq!(left.len(),right.len());
            for (a,b) in left.into_iter().zip(right) {
                if a.is_finite() && b.is_finite() {assert!((a-b).abs()<3e-5+3e-4*a.abs(),"{a} != {b}");}
                else {assert_eq!(a,b);}
            }
        };
        close(host_float(&scores),host_float(&padded_scores));
        close(host_float(&features),host_float(&padded_features.slice([0..3,0..65,0..512])));
        let loss=log_softmax(scores,1).slice([0..3,64..65]).sum().neg()/3.0;
        let padded_loss=log_softmax(padded_scores,1).slice([0..3,64..65]).sum().neg()/3.0;
        close(host_float(&loss),host_float(&padded_loss));
        let gradients=loss.backward();let padded_gradients=padded_loss.backward();
        close(host_float(&input.grad(&gradients).unwrap()),host_float(&padded.grad(&padded_gradients).unwrap().slice([0..3*65,0..width])));
        assert!(host_float(&padded.grad(&padded_gradients).unwrap().slice([3*65..4*65,0..width])).iter().all(|&x|x==0.0));
        close(host_float(&scorer.attention_query.weight.val().grad(&gradients).unwrap()),
            host_float(&scorer.attention_query.weight.val().grad(&padded_gradients).unwrap()));
        close(host_float(&scorer.mlp.first.weight.val().grad(&gradients).unwrap()),
            host_float(&scorer.mlp.first.weight.val().grad(&padded_gradients).unwrap()));
    }

    #[test]
    fn exp004_boundary_selected_span_mean_uses_raw_cover_overlap_cpu() {
        let device=Device::ndarray().autodiff();
        let plan=SlotPlan::queries(&DocumentLayout::packed(vec![vec![3,4]],7),&[vec![1,1]]).unwrap();
        let source=float((1..=28).map(|value|value as f32).collect(),[1,7,4],&device).require_grad();
        let head=PointerHead::new(4,&device);
        let documents=[
            SourcePointerDocument{row:0,document:0,first_token:0,text:"Alice Bob",token_offsets:&[(0,5),(5,6),(6,9)]},
            SourcePointerDocument{row:0,document:1,first_token:3,text:"李!",token_offsets:&[(0,0),(0,0),(0,3),(3,4)]},
        ];
        let context=SourcePointerContext::new(&plan,source.clone(),&documents,head.none.val()).unwrap();
        let endpoint=|token,byte_offset|Some(PointerEndpoint{token,byte_offset});
        let state=PointerState::initial(&context,&[
            [endpoint(1,1),endpoint(2,3),endpoint(0,0),endpoint(1,0)],
            [endpoint(5,0),endpoint(5,3),endpoint(5,3),endpoint(6,1)],
        ]).unwrap();
        let hidden=Tensor::zeros([1,2,4],&device);
        let step=PointerStepOutput {
            pointers:head.logits(hidden.clone(),&context,0..2),hidden,
            annotations:StepOutput{relation:Tensor::zeros([1,2,3],&device),
                evidence_start:Tensor::zeros([1,2,7],&device),evidence_end:Tensor::zeros([1,2,7],&device)},
        };
        let output=BoundaryCandidates::fixed(&context,&state,&step).fixed_output();
        assert_eq!(output.chosen,vec![Some((6,9)),Some((0,5)),Some((0,3)),Some((3,4))]);
        assert_eq!(host_float(&output.selected_span_features),vec![
            9.0,10.0,11.0,12.0,1.0,2.0,3.0,4.0,17.0,18.0,19.0,20.0,25.0,26.0,27.0,28.0]);
        let gradients=output.selected_span_features.sum().backward();
        let actual=host_float(&source.grad(&gradients).unwrap());
        for token in 0..7 {
            let expected=match token {1=>0.0,3..=5=>1.0/3.0,_=>1.0};
            for channel in 0..4 {assert!((actual[token*4+channel]-expected).abs()<1e-6);}
        }
        assert_eq!(raw_covers_to_tokens([(0,5),(5,6),(6,9)].into_iter(),6,9),Some(crate::TokenSpan::new(2,3)));
        assert_eq!(raw_covers_to_tokens([(0,0),(0,0),(0,3),(3,4)].into_iter(),0,3),Some(crate::TokenSpan::new(0,3)));
    }

    #[test]
    fn exp004_boundary_score_gradient_policy_preserves_dropout_rng_and_downstream_gradients_cpu() {
        if isolated_rng_test(concat!(module_path!(),"::exp004_boundary_score_gradient_policy_preserves_dropout_rng_and_downstream_gradients_cpu")) {return;}
        use burn::module::{ModuleVisitor,Param};
        use burn::tensor::Distribution;
        struct ParameterFlags(Vec<bool>);
        impl ModuleVisitor for ParameterFlags {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                // Initialize every shared parameter before resetting the dropout RNG.
                self.0.push(param.val().is_require_grad());
            }
        }
        struct NoParameterGradients<'a>(&'a burn::tensor::Gradients);
        impl ModuleVisitor for NoParameterGradients<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                assert!(param.val().grad(self.0).is_none(),"unused score parameter has a gradient: {:?}",param.id);
            }
        }
        let device=Device::ndarray().autodiff();
        let (mut scorer,head,context,_,mut step,source)=fixture(&device);
        let (_,other_head,other_context,_,mut other_step,other_source)=fixture(&device);
        let endpoint=|token,byte_offset|Some(PointerEndpoint{token,byte_offset});
        let mut observations=vec![[None;4];12];
        observations[0]=[endpoint(0,0),endpoint(0,1),endpoint(1,0),endpoint(1,2)];
        observations[1][0]=endpoint(3,0);observations[1][1]=endpoint(3,1);
        let state=PointerState::initial(&context,&observations).unwrap();
        let other_state=PointerState::initial(&other_context,&observations).unwrap();
        for field in 0..4 {
            step.pointers.byte_queries[field]=step.pointers.byte_queries[field].clone().inner().autodiff().require_grad();
            other_step.pointers.byte_queries[field]=other_step.pointers.byte_queries[field].clone().inner().autodiff().require_grad();
        }
        let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        let other_candidates=scorer.candidates(&other_head,&other_context,&other_state,&other_step,&factorized_log_marginals(&other_step),None);
        assert_eq!(candidates.scored_roles,vec![3,4,5],"both fixed and actually predicted roles are required");
        // Equal output scores select the first legal source option, so byte-feature gradients are exercised.
        scorer.score_projection.weight=Param::from_tensor(Tensor::zeros([512,1],&device).require_grad());
        let mut before=ParameterFlags(Vec::new());scorer.visit(&mut before);
        assert!(!before.0.is_empty()&&before.0.iter().all(|&flag|flag));
        assert_eq!(scorer.mlp.first_dropout.prob,0.1);
        assert_eq!(scorer.mlp.second_dropout.prob,0.1);
        assert!(scorer.mlp.first_dropout.training.is_enabled()&&scorer.mlp.second_dropout.training.is_enabled());
        device.seed(196131);
        let no_scoring_rng=host_float(&Tensor::<1>::random([17],Distribution::Uniform(0.0,1.0),&device));
        device.seed(196131);
        let tracked=scorer.forward(&candidates,&vec![true;candidates.scored_roles.len()]);
        let tracked_rng=host_float(&Tensor::<1>::random([17],Distribution::Uniform(0.0,1.0),&device));
        device.seed(196131);
        let untracked=scorer.forward(&other_candidates,&vec![false;other_candidates.scored_roles.len()]);
        let untracked_rng=host_float(&Tensor::<1>::random([17],Distribution::Uniform(0.0,1.0),&device));
        assert_eq!(tracked_rng,untracked_rng,"score gradient policy must consume identical dropout draws");
        assert_ne!(tracked_rng,no_scoring_rng,"unobserved roles must actually consume training dropout draws");
        assert_eq!(host_float(&tracked.logits),host_float(&untracked.logits));
        assert_eq!(host_float(&tracked.probabilities),host_float(&untracked.probabilities));
        assert_eq!(host_int(&tracked.selected_indices),host_int(&untracked.selected_indices));
        assert_eq!(tracked.chosen,untracked.chosen);
        assert_eq!(host_float(&tracked.selected_span_features),host_float(&untracked.selected_span_features));
        assert_eq!(host_float(&tracked.selected_byte_probability),host_float(&untracked.selected_byte_probability));
        assert_eq!(host_float(&tracked.selected_byte_entropies),host_float(&untracked.selected_byte_entropies));
        let mut after=ParameterFlags(Vec::new());scorer.visit(&mut after);
        assert_eq!(before.0,after.0,"the original module must remain trainable");
        assert!(scorer.mlp.first_dropout.training.is_enabled()&&scorer.mlp.second_dropout.training.is_enabled());
        let rows=candidates.owners.len();
        let span_weights=float((0..rows*4).map(|i|(i as f32+1.0)/31.0).collect(),[rows,4],&device);
        let byte_weights=float((0..rows*2).map(|i|(i as f32+1.0)/19.0).collect(),[rows,2],&device);
        let scored=candidates.scored_roles.len();
        let query_weights=float((0..scored*4).map(|i|(i as f32+2.0)/43.0).collect(),[scored,4],&device);
        let loss=(tracked.selected_span_features*span_weights.clone()).sum()
            +(tracked.selected_byte_probability*byte_weights.clone()).sum()
            +(candidates.query.clone()*query_weights.clone()).sum();
        let other_loss=(untracked.selected_span_features*span_weights).sum()
            +(untracked.selected_byte_probability*byte_weights).sum()
            +(other_candidates.query.clone()*query_weights).sum();
        assert_eq!(host_float(&loss),host_float(&other_loss));
        let gradients=loss.backward();let other_gradients=other_loss.backward();
        let close=|left:Vec<f32>,right:Vec<f32>| {
            assert_eq!(left.len(),right.len());
            for (a,b) in left.into_iter().zip(right) {
                assert!(a.is_finite()&&b.is_finite());
                assert!((a-b).abs()<1e-6+1e-4*a.abs(),"{a} != {b}");
            }
        };
        let source_gradient=host_float(&source.grad(&gradients).unwrap());
        assert!(source_gradient.iter().any(|x|x.abs()>1e-8));
        close(source_gradient,host_float(&other_source.grad(&other_gradients).unwrap()));
        let query_gradient=host_float(&step.hidden.grad(&gradients).unwrap());
        assert!(query_gradient.iter().any(|x|x.abs()>1e-8));
        close(query_gradient,host_float(&other_step.hidden.grad(&other_gradients).unwrap()));
        let mut any_byte_gradient=false;
        for field in 0..4 {
            let actual=host_float(&step.pointers.byte_queries[field].grad(&gradients).unwrap());
            any_byte_gradient|=actual.iter().any(|x|x.abs()>1e-8);
            close(actual,host_float(&other_step.pointers.byte_queries[field].grad(&other_gradients).unwrap()));
        }
        assert!(any_byte_gradient,"original selected-byte features must retain their gradient path");
        scorer.visit(&mut NoParameterGradients(&gradients));
        scorer.visit(&mut NoParameterGradients(&other_gradients));
        // A non-leaf's gradient-retention flag is not a graph-participation test.
        // Probe actual score-parameter gradients on fresh graphs, separately from downstream parity.
        for enabled in [true,false] {
            let (_,probe_head,probe_context,probe_state,probe_step,probe_source)=fixture(&device);
            let probe_candidates=scorer.candidates(&probe_head,&probe_context,&probe_state,&probe_step,&factorized_log_marginals(&probe_step),None);
            let probe=scorer.forward(&probe_candidates,&vec![enabled;probe_candidates.scored_roles.len()]);
            let valid_logit=probe.logits.slice([0..1,64..65]).sum();
            assert!(host_float(&valid_logit)[0].is_finite(),"NONE is an actual valid scored option");
            // Source pooling supplies a real autodiff root even when scoring is untracked.
            let gradients=(valid_logit+probe.selected_span_features.sum()).backward();
            let score_gradient=scorer.score_projection.weight.val().grad(&gradients);
            if enabled {
                let values=host_float(&score_gradient.expect("tracked score parameter gradient"));
                assert!(values.iter().all(|value|value.is_finite()));
                assert!(values.iter().any(|value|value.abs()>1e-8),"the valid-logit probe must train the original score head");
            } else {
                assert!(score_gradient.is_none(),"prediction-only scoring must not train the original score head");
                scorer.visit(&mut NoParameterGradients(&gradients));
            }
            let values=host_float(&probe_source.grad(&gradients).expect("original selected-source pooling gradient"));
            assert!(values.iter().all(|value|value.is_finite()));
            assert!(values.iter().any(|value|value.abs()>1e-8));
        }
    }

    #[test]
    fn exp004_boundary_observed_roles_bypass_poisoned_network_and_candidates_cpu() {
        if isolated_rng_test(concat!(module_path!(),"::exp004_boundary_observed_roles_bypass_poisoned_network_and_candidates_cpu")) {return;}
        use burn::module::{ModuleMapper,Param};
        use burn::tensor::Distribution;
        struct Poison;
        impl ModuleMapper for Poison {
            fn map_float<const D:usize>(&mut self,param:Param<Tensor<D>>)->Param<Tensor<D>> {
                param.map(|value|Tensor::full(value.dims(),f32::NAN,&value.device()).require_grad())
            }
        }
        let device=Device::ndarray().autodiff();
        let (scorer,head,context,_,mut step,source)=fixture(&device);
        let scorer=scorer.map(&mut Poison);
        let point=|token,byte_offset|Some(PointerEndpoint{token,byte_offset});
        let mut observations=vec![[None;4];12];
        observations[0]=[point(1,0),point(1,2),point(8,0),point(8,0)];
        observations[1]=[point(3,0),point(3,1),point(4,0),point(4,1)];
        observations[4]=[point(0,0),point(0,2),point(1,0),point(1,1)];
        let state=PointerState::initial(&context,&observations).unwrap();
        step.hidden=Tensor::full([3,4,4],f32::NAN,&device).require_grad();
        step.pointers.token=std::array::from_fn(|_|Tensor::full([3,4,9],f32::NAN,&device));
        step.pointers.byte_queries=std::array::from_fn(|_|Tensor::full([3,4,4],f32::NAN,&device));
        device.seed(71813);
        let expected_rng=host_float(&Tensor::<1>::random([11],Distribution::Uniform(0.0,1.0),&device));
        device.seed(71813);
        let generic=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        let candidates=BoundaryCandidates::fixed(&context,&state,&step);
        for prepared in [&generic,&candidates] {
            assert!(prepared.scored_roles.is_empty()&&prepared.spans.is_empty()&&prepared.valid.is_empty());
            assert_eq!(prepared.source_indices.dims(),[0,2]);
            assert_eq!(prepared.byte_probability.dims(),[0,2]);
            assert_eq!(prepared.query.dims(),[0,4]);
            for field in 0..4 {assert_eq!(host_float(&prepared.token_probabilities[field]),
                host_float(&state.token[field].clone().mask_fill(context.outside.clone(),0.0).mask_fill(context.query_missing.clone(),0.0)));}
        }
        let output=candidates.fixed_output();
        let actual_rng=host_float(&Tensor::<1>::random([11],Distribution::Uniform(0.0,1.0),&device));
        assert_eq!(expected_rng,actual_rng,"fixed preparation must execute no stochastic score network");
        assert_eq!(output.logits.dims(),[0,65]);assert_eq!(output.selected_indices.dims(),[0]);
        assert_eq!(output.chosen,vec![Some((1,3)),None,Some((0,1)),Some((1,2)),Some((0,2)),Some((2,3))]);
        assert_eq!(host_float(&output.selected_probability),vec![1.0;6]);
        assert_eq!(host_float(&output.none_probability),vec![0.0,1.0,0.0,0.0,0.0,0.0]);
        assert_eq!(host_float(&output.selected_byte_probability),vec![1.0;12]);
        assert_eq!(host_float(&output.entropies),vec![0.0;6]);
        assert_eq!(host_float(&output.selected_byte_entropies),vec![0.0;12]);
        assert!(host_float(&output.selected_span_features).iter().all(|value|value.is_finite()));
        let labels=vec![BoundaryGold::Spans(vec![(0,1)]);6];
        let targets=BoundaryTargets::new(&candidates,&labels,&[1.0;6],&device).unwrap();
        assert_eq!(targets.count,0);assert!(targets.score_gradients.is_empty());
        let gradients=output.selected_span_features.sum().backward();
        let source_gradient=host_float(&source.grad(&gradients).unwrap());
        assert!(source_gradient.iter().all(|value|value.is_finite()));
        assert!(source_gradient.iter().any(|value|value.abs()>1e-8));
        assert!(source_gradient[64..].iter().all(|&value|value==0.0));
        assert!(step.hidden.grad(&gradients).is_none());
        assert!(scorer.mlp.first.weight.val().grad(&gradients).is_none());
        assert!(scorer.attention_query.weight.val().grad(&gradients).is_none());
    }

    #[test]
    fn exp004_boundary_mixed_known_mask_matches_dense_known_loss_and_gradients_cpu() {
        use burn::nn::DropoutConfig;
        let device=Device::ndarray().autodiff();
        let (mut scorer,head,context,state,step,source)=fixture(&device);
        let (_,other_head,other_context,other_state,other_step,other_source)=fixture(&device);
        scorer.mlp.first_dropout=DropoutConfig::new(0.0).init();
        scorer.mlp.second_dropout=DropoutConfig::new(0.0).init();
        let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        let other=scorer.candidates(&other_head,&other_context,&other_state,&other_step,&factorized_log_marginals(&other_step),None);
        let mut gold=vec![BoundaryGold::Unknown;6];
        for role in [0,1,4] {gold[role]=BoundaryGold::Spans(vec![if role==4 {(0,2)}else{(0,1)}]);}
        let targets=BoundaryTargets::new(&candidates,&gold,&[1.0;6],&device).unwrap();
        assert_eq!(targets.score_gradients,vec![true,true,false,false,true,false]);
        let split=scorer.forward(&candidates,&targets.score_gradients);
        let dense=scorer.forward(&other,&[true;6]);
        let close=|left:Vec<f32>,right:Vec<f32>| {
            assert_eq!(left.len(),right.len());
            for (a,b) in left.into_iter().zip(right) {
                if a.is_finite()&&b.is_finite() {assert!((a-b).abs()<2e-5+2e-4*b.abs(),"{a} != {b}");}
                else {assert_eq!(a,b);}
            }
        };
        close(host_float(&split.logits),host_float(&dense.logits));
        let loss=targets.loss(&split);let reference=targets.loss(&dense);
        close(host_float(&loss),host_float(&reference));
        let gradients=loss.backward();let reference_gradients=reference.backward();
        let source_gradient=host_float(&source.grad(&gradients).unwrap());
        assert!(source_gradient[12..20].iter().all(|&value|value==0.0),"a wholly unknown document contributes no score gradient");
        close(source_gradient,host_float(&other_source.grad(&reference_gradients).unwrap()));
        let query_gradient=host_float(&step.hidden.grad(&gradients).unwrap());
        close(query_gradient.clone(),host_float(&other_step.hidden.grad(&reference_gradients).unwrap()));
        assert!(query_gradient[4..8].iter().all(|&value|value==0.0),"unknown query rows contribute no score gradient");
        close(host_float(&scorer.mlp.first.weight.val().grad(&gradients).unwrap()),
            host_float(&scorer.mlp.first.weight.val().grad(&reference_gradients).unwrap()));
        close(host_float(&scorer.attention_query.weight.val().grad(&gradients).unwrap()),
            host_float(&scorer.attention_query.weight.val().grad(&reference_gradients).unwrap()));
        close(host_float(&scorer.score_projection.weight.val().grad(&gradients).unwrap()),
            host_float(&scorer.score_projection.weight.val().grad(&reference_gradients).unwrap()));
    }

    #[test]
    fn exp004_boundary_provided_onehot_features_and_gradients_are_finite_cpu() {
        use crate::learned_output::probability_entropy;
        let device=Device::ndarray().autodiff();
        let (_,_,context,_,step,source)=fixture(&device);
        let point=|token,byte_offset|Some(PointerEndpoint{token,byte_offset});
        let mut observations=vec![[None;4];12];
        observations[0]=[point(0,0),point(0,1),point(8,0),point(8,0)];
        observations[1]=[point(3,0),point(3,1),point(4,0),point(4,1)];
        observations[4]=[point(0,0),point(0,2),point(1,0),point(1,1)];
        let mut state=PointerState::initial(&context,&observations).unwrap();
        for field in 0..4 {state.token[field]=state.token[field].clone().inner().autodiff().require_grad();}
        let candidates=BoundaryCandidates::fixed(&context,&state,&step);
        let output=candidates.fixed_output();
        assert!(candidates.scored_roles.is_empty());
        assert_eq!(host_float(&output.entropies),vec![0.0;6]);
        assert_eq!(host_float(&output.selected_byte_entropies),vec![0.0;12]);
        assert_eq!(host_float(&output.selected_byte_probability),vec![1.0;12]);
        let source_features=host_float(&output.selected_span_features);
        assert!(source_features.iter().all(|value|value.is_finite()));
        assert_eq!(&source_features[4..8],&[0.0;4],"observed NONE has an empty source mean");
        let valid=float(context.slot_documents.iter().flat_map(|row|row.iter().map(|doc|if doc.is_some(){1.0}else{0.0})).collect(),[3,4],&device);
        let byte_values=Tensor::<1,Int>::arange(0..context.byte_classes as i64,&device)
            .reshape([1,1,context.byte_classes]).expand([3,4,context.byte_classes]);
        let bytes=byte_values.equal(state.observed_offsets.clone().slice([0..3,0..4,0..1]).expand([3,4,context.byte_classes]))
            .float().mask_fill(valid.clone().lower_elem(0.5).unsqueeze_dim(2),0.0).require_grad();
        let features=crate::commitment::writing_statistics(&state.token[0],&bytes,&state.token[0].clone().argmax(2),context.none);
        assert!(host_float(&features).iter().all(|value|value.is_finite()),"writing summaries at supplied point values are finite");
        let point_entropies:Vec<_>=candidates.token_probabilities.iter().map(|probability|
            probability_entropy(probability.clone().reshape([12,context.none+1]))
        ).collect();
        for entropy in &point_entropies {assert_eq!(host_float(entropy),vec![0.0;12]);}
        // Real fixed-byte distributions include both one-hot rows and all-zero padded rows.
        let byte_entropy=probability_entropy(bytes.clone().reshape([12,context.byte_classes]));
        assert_eq!(host_float(&byte_entropy),vec![0.0;12]);
        let byte_log_input=bytes.clone().reshape([12,context.byte_classes]);
        let byte_log_feature=log_probability_feature(byte_log_input.clone(),byte_log_input.equal_elem(0.0));
        assert!(host_float(&byte_log_feature).iter().all(|value|value.is_finite()));
        let real_rows=int(vec![0,1,4],[3],&device);
        let entropy_loss=Tensor::cat(point_entropies.into_iter().map(|entropy|entropy.select(0,real_rows.clone())).collect(),0).sum();
        let loss=entropy_loss+byte_entropy.select(0,real_rows.clone()).sum()
            +byte_log_feature.reshape([12,context.byte_classes]).select(0,real_rows).sum()+output.selected_span_features.sum();
        assert!(host_float(&loss)[0].is_finite());
        let gradients=loss.backward();
        for field in 0..4 {
            let gradient=host_float(&state.token[field].grad(&gradients).expect("point-feature backward"));
            assert!(gradient.iter().all(|value|value.is_finite()));
            for row in 0..12 {if ![0,1,4].contains(&row) {
                assert!(gradient[row*9..(row+1)*9].iter().all(|&value|value==0.0),"padded point features have zero gradients");
            }}
        }
        for gradient in host_float(&bytes.grad(&gradients).unwrap()) {
            assert!(f64::from(gradient).abs()<1e-4,
                "one-hot/zero entropy and log-feature derivatives cancel; padded rows stay zero");
        }
        let source_gradient=host_float(&source.grad(&gradients).expect("original supplied-span mean backward"));
        assert!(source_gradient.iter().all(|value|value.is_finite()));
        assert!(source_gradient.iter().any(|value|value.abs()>1e-8));
        assert!(source_gradient[64..].iter().all(|&value|value==0.0));
        for row in 0..3 {for token in 0..8 {for channel in 0..4 {
            let selected=match row {0=>[0,3,4].contains(&token),1=>[0,1].contains(&token),_=>false};
            assert_eq!(source_gradient[(row*8+token)*4+channel],if selected {1.0}else{0.0},
                "NONE and padded source means add no gradient");
        }}}
    }

    #[test]
    fn exp004_boundary_zero_width_interiors_are_zero_with_finite_gradients_cpu() {
        let device=Device::ndarray().autodiff();
        let (scorer,head,context,state,step,source)=fixture(&device);
        let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        let count=candidates.scored_roles.len()*65;
        let indices=host_int(&candidates.interior_indices);let widths=host_float(&candidates.widths);
        let token_indices=host_int(&candidates.token_indices);
        let first=candidates.interior_indices.clone().slice([0..count,0..1]).reshape([count]);
        let last=candidates.interior_indices.clone().slice([0..count,1..2]).reshape([count]);
        let prefix=source_prefix(candidates.interior_source());
        let interior=(prefix.clone().select(0,last)-prefix.select(0,first))
            /candidates.widths.clone().clamp_min(1.0);
        let values=host_float(&interior);let source_values=host_float(&context.h_final);
        let mut nonempty=Vec::with_capacity(count);let mut same_token=0;let mut adjacent=0;let mut interior_count=0;
        for row in 0..count {
            let role=row/65;let option=row%65;let owner=candidates.owners[candidates.scored_roles[role]];
            let start=token_indices[row*2] as usize;let end=token_indices[row*2+1] as usize;
            let span=candidates.spans[role][option];
            let has_interior=span.is_some()&&end>start+1;
            nonempty.push(has_interior);
            if !has_interior {
                assert_eq!(&values[row*4..row*4+4],&[0.0;4]);
                assert_eq!(&indices[row*2..row*2+2],&[0,0]);
                assert_eq!(widths[row],1.0);
                if span.is_some()&&start==end {same_token+=1;}
                if span.is_some()&&end==start+1 {adjacent+=1;}
            } else {
                interior_count+=1;
                for channel in 0..4 {
                    let expected=(start+1..end).map(|token|f64::from(source_values[(owner.row*context.none+token)*4+channel])).sum::<f64>()/(end-start-1) as f64;
                    assert!((f64::from(values[row*4+channel])-expected).abs()<2e-6);
                }
            }
        }
        assert!(same_token>0&&adjacent>0&&interior_count>0,"empty and nonempty strict interiors must both be exercised");
        let empty_loss=interior.mask_fill(boolean(nonempty,[count,1],&device),0.0).sum();
        assert_eq!(host_float(&empty_loss),vec![0.0]);
        let gradients=empty_loss.backward();
        assert!(host_float(&source.grad(&gradients).unwrap()).iter().all(|&value|value==0.0),"empty means have zero source gradient");
        // The actual score path also sees observed one-hot fields and zero-width interiors.
        let (scorer,head,context,_,step,source)=fixture(&device);
        let mut observations=vec![[None;4];12];
        observations[0][0]=Some(PointerEndpoint{token:1,byte_offset:0});
        let state=PointerState::initial(&context,&observations).unwrap();
        let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        assert_eq!(candidates.field_observed.dims(),[3,4,4]);
        assert_eq!(host_float(&candidates.field_observed),host_float(&state.observed));
        assert_eq!(&host_float(&candidates.field_observed)[..4],&[1.0,0.0,0.0,0.0],
            "a predicted role still retains its single observed endpoint flag");
        assert!(host_float(&candidates.token_logp).iter().all(|value|value.is_finite()));
        assert!(host_float(&candidates.byte_entropies).iter().all(|value|value.is_finite()));
        let mut gold=vec![BoundaryGold::Unknown;candidates.owners.len()];
        gold[0]=BoundaryGold::Spans(vec![(1,3)]);
        let targets=BoundaryTargets::new(&candidates,&gold,&vec![1.0;gold.len()],&device).unwrap();
        assert_eq!(targets.count,1);
        let output=scorer.forward(&candidates,&targets.score_gradients);
        assert!(host_float(&output.probabilities).iter().all(|value|value.is_finite()));
        assert!(host_float(&output.selected_span_features).iter().all(|value|value.is_finite()));
        let loss=targets.loss(&output)+candidates.byte_entropies.clone().sum()*0.01;
        assert!(host_float(&loss)[0].is_finite());
        let gradients=loss.backward();
        let source_gradient=host_float(&source.grad(&gradients).unwrap());
        assert!(source_gradient.iter().all(|value|value.is_finite()));
        assert!(source_gradient.iter().any(|value|value.abs()>1e-8));
        assert!(host_float(&scorer.mlp.first.weight.val().grad(&gradients).unwrap()).iter().all(|value|value.is_finite()));
    }

    #[test]
    fn exp004_boundary_log_features_select_zero_and_absent_before_log_f64_cpu() {
        let device=Device::ndarray().autodiff();
        let values=vec![0.0,-1.0,1.0,0.25,1e-20,1e-35];
        let probability=float(values.clone(),[2,3],&device).require_grad();
        let missing=boolean(vec![true,true,false,false,false,false],[2,3],&device);
        let output=log_probability_feature(probability.clone(),missing);
        for (index,actual) in host_float(&output).into_iter().enumerate() {
            let expected=if index<2 {f64::from((1e-30f32).ln())} else {f64::from(values[index]).ln()};
            assert!((f64::from(actual)-expected).abs()<2e-5,"exact positive log feature at {index}");
        }
        let gradients=output.sum().backward();
        for (index,actual) in host_float(&probability.grad(&gradients).unwrap()).into_iter().enumerate() {
            let expected=if index<2 {0.0} else {1.0/f64::from(values[index])};
            assert!(actual.is_finite());
            assert!((f64::from(actual)-expected).abs()<=1e-6*expected.abs().max(1.0),
                "zero/absent inputs have zero adjoints; positive inputs keep 1/p");
        }
        let invalid=float(vec![f32::NAN,f32::INFINITY,f32::NEG_INFINITY,-0.5],[1,4],&device);
        let output=log_probability_feature(invalid,boolean(vec![false;4],[1,4],&device));
        let output=host_float(&output);
        assert!(output[0].is_nan()&&output[1]==f32::INFINITY&&output[2].is_nan()&&output[3].is_nan(),
            "nonfinite and negative real probabilities are not replaced");
    }

    #[test]
    fn exp004_boundary_output_entropy_zero_underflow_and_tiny_positive_f64_cpu() {
        let device=Device::ndarray().autodiff();
        let (scorer,head,context,state,step,_)=fixture(&device);
        let candidates=scorer.candidates(&head,&context,&state,&step,&factorized_log_marginals(&step),None);
        let scored=candidates.scored_roles.len();
        let data:Vec<f32>=candidates.valid.iter().enumerate().flat_map(|(row,valid)| {
            let tiny=valid[..64].iter().position(|&value|value).expect("fixture has source spans");
            (0..65).map(move |option|if option==64 {0.0}
                else if !valid[option] {f32::NEG_INFINITY}
                else if row%2==1&&option==tiny {(1e-20f32).ln()}
                else {-1000.0})
        }).collect();
        let logits=float(data,[scored,65],&device).require_grad();
        let output=candidates.output(logits.clone());
        let actual=host_float(&output.entropies);
        for (row,probabilities) in host_float(&output.probabilities).chunks(65).enumerate() {
            let expected=-probabilities.iter().copied().filter(|&p|p>0.0)
                .map(|p|{let p=f64::from(p);p*p.ln()}).sum::<f64>();
            assert!(actual[row].is_finite());
            assert!((f64::from(actual[row])-expected).abs()<=1e-5*expected.abs().max(1e-25));
            if row%2==0 {assert_eq!(actual[row],0.0);} else {assert!(actual[row]>0.0);}
        }
        let gradients=output.entropies.sum().backward();
        let actual=host_float(&logits.grad(&gradients).unwrap());
        assert!(actual.iter().all(|value|value.is_finite()));
        for row in (0..scored).step_by(2) {assert!(actual[row*65..(row+1)*65].iter().all(|&value|value==0.0));}
    }

    #[test]
    fn exp004_boundary_attention_mask_is_dense_with_f64_values_and_gradients_cpu() {
        let device=Device::ndarray().autodiff();
        let rows=3;let shape=[rows,4,65,65];let count=rows*4*65*65;
        let outside:Vec<bool>=(0..rows).flat_map(|row|(0..65).map(move |key|
            match row {0=>key%3==0&&key!=64,1=>![2,17,64].contains(&key),_=>key!=64}
        )).collect();
        let mask=attention_outside_mask(boolean(outside.clone(),[rows,65],&device));
        assert_eq!(mask.dims(),shape);
        let actual=mask.to_data().try_to_vec_as::<bool>().unwrap();
        let expected:Vec<_>=(0..rows).flat_map(|row|(0..4*65*65).map({
            let outside=&outside;move |index|outside[row*65+index%65]
        })).collect();
        assert_eq!(actual,expected,"all heads and queries retain every key's original mask");
        let primitive=mask.clone().inner().try_into_primitive::<burn::backend::NdArray>().expect("NdArray bool primitive");
        let burn::backend::ndarray::NdArrayTensor::Bool(storage)=primitive else {panic!("expected boolean storage");};
        assert_eq!(storage.view().strides(),&[(4*65*65) as isize,(65*65) as isize,65,1],
            "attention receives dense storage, not repeated head/query zero strides");
        let scores:Vec<f32>=(0..count).map(|index|((index*7%101) as f32-50.0)/31.0).collect();
        let weights:Vec<f32>=(0..count).map(|index|((index*3%79) as f32-39.0)/23.0).collect();
        let logits=float(scores.clone(),shape,&device).require_grad();
        let probabilities=softmax(logits.clone().mask_fill(mask,f32::NEG_INFINITY),3);
        let values=host_float(&probabilities);
        let gradients=(probabilities*float(weights.clone(),shape,&device)).sum().backward();
        let gradients=host_float(&logits.grad(&gradients).unwrap());
        for group in 0..rows*4*65 {
            let begin=group*65;let row=group/(4*65);
            let maximum=(0..65).filter(|&key|!outside[row*65+key])
                .map(|key|f64::from(scores[begin+key])).fold(f64::NEG_INFINITY,f64::max);
            let normalization=(0..65).filter(|&key|!outside[row*65+key])
                .map(|key|(f64::from(scores[begin+key])-maximum).exp()).sum::<f64>();
            let probability=|key:usize|if outside[row*65+key] {0.0}
                else {(f64::from(scores[begin+key])-maximum).exp()/normalization};
            let mean=(0..65).map(|key|probability(key)*f64::from(weights[begin+key])).sum::<f64>();
            for key in 0..65 {
                let expected=probability(key);
                assert!((f64::from(values[begin+key])-expected).abs()<2e-6);
                let derivative=expected*(f64::from(weights[begin+key])-mean);
                assert!((f64::from(gradients[begin+key])-derivative).abs()<2e-6);
                if outside[row*65+key] {assert_eq!(gradients[begin+key],0.0);}
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_boundary_attention_ce_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"),"explicit Spark CUDA execution requires DRE_TEST_GPU=1");
        gradient_case(&dre_core::gpu_device().autodiff());
    }
}

#[cfg(test)]
#[path="boundary_dirty_tests.rs"]
mod dirty_tests;
