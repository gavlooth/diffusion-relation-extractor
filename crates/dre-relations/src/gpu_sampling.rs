//! GPU-only completion of structured circuit proposals into exact raw intervals.
//!
//! Only immutable source metadata is built on the host. Conditional byte draws,
//! UTF-8/document/coherence masks, raw alias conversion and canonical covered
//! tokens stay on device. No raw-span pair domain is enumerated or repaired.
use burn::prelude::*;
use burn::tensor::{DType,IntDType,TensorData,activation::log_softmax};
use crate::joint_circuit::{CircuitSamples,PreparedSharedRoot,TensorEventRole,LogCircuitFlows};
use crate::plan::int;
use crate::pointer::SourcePointerContext;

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
        let [groups,width]=mask.dims();let allocated=groups*width;
        let prefix=if allocated==0 {Tensor::<1,Int>::zeros([0],&mask.device()).cast(IntDType::I32)}else{
            crate::gpu_metadata::inclusive_scan(mask.clone().reshape([allocated]).int().cast(IntDType::I32))
        };
        Self::from_prefix(mask,prefix)
    }
    /// Reuse an existing global inclusive prefix of the flattened live mask.
    /// Callers may retain that same prefix for sorted-group inverse maps.
    pub fn from_prefix(mask:Tensor<2,Bool>,prefix:Tensor<1,Int>)->Self {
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
            // Invalid prefix destinations may be -1; masked lanes are skipped
            // before any address read/write. Live destinations are unique.
            crate::gpu_metadata::masked_unique_scatter(prefix-1,
                Tensor::<1,Int>::arange(0..allocated as i64,&device).cast(IntDType::I32),live,count,0)
        };
        Self{indices,group_offsets:offsets,count}
    }
}

/// Planning budget for conditional-byte working arrays, independent of the
/// circuit's alias/state tile size. Small byte alphabets batch many addresses.
fn byte_tile_rows(classes: usize) -> usize {
    const WORKING_BYTES: usize = 64 * 1024 * 1024;
    const BYTES_PER_CLASS_ROW: usize = 32;
    (WORKING_BYTES / classes.saturating_mul(BYTES_PER_CLASS_ROW).max(1)).clamp(1, 32768)
}

/// An all-zero byte measure stays impossible, not a uniform distribution.
/// Test every entry so a malformed NaN cannot be mistaken for zero support
/// by a maximum reduction that ignores NaNs.
fn byte_log_probs(logits: Tensor<2>) -> Tensor<2> {
    let dims = logits.dims();
    let absent = logits.clone().equal_elem(f32::NEG_INFINITY).all_dim(1);
    log_softmax(logits.mask_fill(absent.clone().expand(dims), 0.0), 1)
        .mask_fill(absent.expand(dims), f32::NEG_INFINITY)
}

/// Detached complete proposals. Different pointer aliases of the same raw
/// interval retain their addresses here; the persistent pool deduplicates raw
/// tuple identity rather than treating those aliases as different facts.
#[derive(Debug, Clone)]
pub struct GpuTupleProposals {
    /// `[owners,M,5]`, in circuit order R, SS, SE, OS, OE.
    pub coordinates: Tensor<3, Int>,
    pub byte_offsets: Tensor<3, Int>,
    /// `[owners,M,4]`, SS, SE, OS, OE, explicitly I64.
    pub raw_spans: Tensor<3, Int>,
    pub valid: Tensor<2, Bool>,
    /// First rejection: 0 valid, 1 token/byte support, 2 raw order or
    /// source coverage/document, 3 supplied inventory, 4 unavailable positive circuit draw.
    pub rejection_reasons: Tensor<2, Int>,
}

fn reject<const D: usize>(reasons: Tensor<D, Int>, rejected: Tensor<D, Bool>, code: i64) -> Tensor<D, Int> {
    let first = reasons.clone().equal_elem(0).bool_and(rejected);
    reasons.mask_fill(first, code)
}

/// Attached, step-cached byte projections shared by evidence, sampling and
/// exact event scoring. Project each query/source once, not per candidate alias.
#[derive(Debug, Clone)]
pub struct GpuByteProjection {
    pub query: Tensor<3>,
    pub source: Tensor<3>,
}

/// Shared canonical factors, not an owner × token × byte expansion.
/// Raw boundaries use document-local sorted indices; NONE follows the last
/// boundary, and inactive is the reference already factored out of the measure.
#[derive(Debug,Clone)]
pub struct CanonicalByteEvidence {
    pub log_weights:Tensor<3>,
    pub source_aliases:Tensor<3,Int>,
    pub owner_ranges:Tensor<2,Int>,
}

impl CanonicalByteEvidence {
    pub fn without_autodiff(&self)->Self {
        Self {log_weights:self.log_weights.clone().inner(),source_aliases:self.source_aliases.clone(),
            owner_ranges:self.owner_ranges.clone()}
    }

    fn neutral(batch:usize,owners:usize,width:usize,classes:usize,device:&Device)->Self {
        Self {log_weights:Tensor::zeros([owners,4,2],device),
            source_aliases:Tensor::zeros([batch,width,classes],device),
            owner_ranges:Tensor::cat(vec![Tensor::zeros([owners,1],device),Tensor::ones([owners,1],device)],1)}
    }

    /// Read only the sampled source rows, preserving the shared canonical tensor.
    fn selected_log_weights(&self,owners:Tensor<1,Int>,sources:Tensor<1,Int>,field:usize)->Tensor<2> {
        let [batch,width,classes]=self.source_aliases.dims();
        let rows=owners.dims()[0];
        let [owner_count,_,support]=self.log_weights.dims();
        let ranges=self.owner_ranges.clone().select(0,owners.clone());
        let first=ranges.clone().slice([0..rows,0..1]);
        let end=ranges.slice([0..rows,1..2]);
        let aliases=self.source_aliases.clone().reshape([batch*width,classes]).select(0,sources.clone());
        let none=(sources%width as i64).equal_elem((width-1) as i64).reshape([rows,1]).expand([rows,classes]);
        let outside_owner=aliases.clone().lower(first.clone()).bool_or(aliases.clone().greater_equal(end.clone()))
            .bool_and(none.clone().bool_not());
        let indices=(aliases-first.clone()).mask_where(none,(end-first).expand([rows,classes]));
        let invalid=indices.clone().lower_elem(0).bool_or(indices.clone().greater_equal_elem(support as i64)).bool_or(outside_owner);
        let indices=(owners.cast(IntDType::I64).reshape([rows,1])*4+field as i64)*support as i64
            +indices.mask_fill(invalid.clone(),0).cast(IntDType::I64);
        self.log_weights.clone().reshape([owner_count*4*support]).select(0,indices.reshape([rows*classes]))
            .reshape([rows,classes]).mask_fill(invalid,f32::NEG_INFINITY)
    }
}

/// One unrestricted canonical pushforward draw. Invalid emitted spans remain
/// valid circuit outcomes; only padding or an undefined conditional is invalid.
#[derive(Debug,Clone)]
pub struct GpuJointSample {
    pub tokens:Tensor<4,Int>,
    pub bytes:Tensor<3,Int>,
    pub valid:Tensor<3,Bool>,
}

impl GpuByteProjection {
    pub fn new(byte_queries: &[Tensor<3>;4], context: &SourcePointerContext) -> Self {
        let [batch,width,hidden] = context.values.dims();
        let owners = byte_queries[0].dims()[0]*byte_queries[0].dims()[1];
        let classes = context.byte_classes;
        let offsets = context.offset_features.clone().transpose();
        let scale = (hidden as f64).sqrt();
        Self {
            query: Tensor::cat(byte_queries.iter().map(|query|query.clone().reshape([owners,hidden])
                .matmul(offsets.clone())/scale).collect(),0).reshape([4,owners,classes]),
            source: (context.values.clone().reshape([batch*width,hidden]).matmul(offsets)/scale).reshape([batch,width,classes]),
        }
    }

    /// Select valid points before sorting, normalize each distinct
    /// (owner,field,token) distribution once, then scatter to original ordinals.
    pub fn point_log_probs(&self,context:&SourcePointerContext,owners:Tensor<1,Int>,fields:Tensor<1,Int>,
        tokens:Tensor<1,Int>,bytes:Tensor<1,Int>,live:Tensor<1,Bool>,weights:Option<&CanonicalByteEvidence>)->Tensor<1> {
        let count=owners.dims()[0];let device=self.query.device();
        if count==0 {
            dre_core::profile::phase_values("byte_point_inventory",&[0.0,0.0]);
            return Tensor::zeros([0],&device);
        }
        for value in [&fields,&tokens,&bytes]{assert_eq!(value.dims(),[count]);}
        assert_eq!(live.dims(),[count]);assert!(count<=i32::MAX as usize,"byte point inventory fits i32");
        let [field_count,owner_count,classes]=self.query.dims();let [batch,width,source_classes]=self.source.dims();
        assert_eq!(field_count,4);assert_eq!(classes,source_classes);assert!(batch>0&&owner_count%batch==0);
        let queries=owner_count/batch;
        let domain=owner_count.checked_mul(4).and_then(|value|value.checked_mul(width)).expect("byte condition domain fits usize");
        let point_stride=count+1;
        let maximum_key=domain.checked_mul(classes).and_then(|value|value.checked_mul(point_stride))
            .and_then(|value|value.checked_add(count)).expect("byte point key fits usize");
        assert!(maximum_key<=i64::MAX as usize,"byte point sorting key fits i64");
        let owners=owners.inner();let fields=fields.inner();let tokens=tokens.inner();let bytes=bytes.inner();
        let live=live.inner().bool_and(owners.clone().greater_equal_elem(0)).bool_and(owners.clone().lower_elem(owner_count as i64))
            .bool_and(fields.clone().greater_equal_elem(0)).bool_and(fields.clone().lower_elem(4))
            .bool_and(tokens.clone().greater_equal_elem(0)).bool_and(tokens.clone().lower_elem(width as i64))
            .bool_and(bytes.clone().greater_equal_elem(0)).bool_and(bytes.clone().lower_elem(classes as i64));
        let selected=CompactIndices::from_mask(live.reshape([1,count]));
        let live_count=selected.count;
        dre_core::profile::phase_values("byte_point_inventory",&[count as f32,live_count as f32]);
        if live_count==0 {
            dre_core::profile::phase_values("byte_condition_inventory",&[0.0,0.0,classes as f32]);
            return Tensor::full([count],f32::NEG_INFINITY,&device);
        }
        let original=selected.indices;
        // Wide arithmetic begins only after invalid/padded point rows are gone.
        let owners=owners.select(0,original.clone()).cast(IntDType::I64);
        let fields=fields.select(0,original.clone()).cast(IntDType::I64);
        let tokens=tokens.select(0,original.clone()).cast(IntDType::I64);
        let bytes=bytes.select(0,original.clone()).cast(IntDType::I64);
        let condition=(owners*4+fields)*width as i64+tokens;
        let point=condition*classes as i64+bytes;
        // Original ordinals explicitly break ties, independently of GPU sort
        // stability or the compact point inventory's physical row positions.
        let (sorted,permutation)=(point*point_stride as i64+original.clone().cast(IntDType::I64)).sort_with_indices(0);
        let packed=sorted/point_stride as i64;
        let condition=packed.clone()/classes as i64;let sorted_bytes=(packed%classes as i64).cast(IntDType::I32);
        let first=if live_count==1 {Tensor::<1,Int>::ones([1],&device).not_equal_elem(0)}else {
            Tensor::cat(vec![Tensor::<1,Int>::ones([1],&device).not_equal_elem(0),
                condition.clone().slice([1..live_count]).not_equal(condition.clone().slice([0..live_count-1]))],0)
        };
        let prefix=crate::gpu_metadata::inclusive_scan(first.clone().int().cast(IntDType::I32));
        let selected=CompactIndices::from_prefix(first.reshape([1,live_count]),prefix.clone());
        let unique_count=selected.count;
        let keys=condition.select(0,selected.indices.clone());
        let groups=prefix-1;
        let offsets=Tensor::cat(vec![selected.indices,Tensor::<1,Int>::full([1],live_count as i64,&device).cast(IntDType::I32)],0);
        let query_offsets=crate::circuit_byte_aliases::group_offsets(keys.clone(),owner_count*4,width);
        let source_id=(keys.clone()/width as i64/4/queries as i64)*width as i64+keys.clone()%width as i64;
        let source_stride=unique_count+1;
        assert!(batch.checked_mul(width).and_then(|value|value.checked_mul(source_stride))
            .is_some_and(|value|value<=i64::MAX as usize),"byte source ordering key fits i64");
        let (sorted_sources,source_order)=(source_id*source_stride as i64
            +Tensor::<1,Int>::arange(0..unique_count as i64,&device).cast(IntDType::I64)).sort_with_indices(0);
        let source_offsets=crate::circuit_byte_aliases::group_offsets(sorted_sources/source_stride as i64,batch*width,1);
        let neutral;
        let evidence=match weights {Some(weights)=>weights,None=>{
            neutral=CanonicalByteEvidence::neutral(batch,owner_count,width,classes,&device);&neutral}};
        let sorted_values=crate::circuit_byte_condition::log_probs(self.query.clone(),self.source.clone(),
            evidence.log_weights.clone().permute([1,0,2]),evidence.source_aliases.clone(),evidence.owner_ranges.clone(),
            context.byte_outside.clone().float(),keys,offsets,groups,sorted_bytes,source_order,query_offsets,source_offsets);
        dre_core::profile::phase_values("byte_condition_inventory",&[live_count as f32,unique_count as f32,classes as f32]);
        // Original live ordinals are unique; sorting only permutes their order.
        crate::gpu_metadata::unique_scatter(sorted_values,original.select(0,permutation),count,f32::NEG_INFINITY)
    }
}

#[cfg(test)]
#[path = "gpu_byte_point_tests.rs"]
mod point_tests;

#[cfg(test)]
#[path = "gpu_sampling_tests.rs"]
mod sampling_tests;

/// Source lookup tensors uploaded once per source/query layout and reused by
/// every step. Their size is linear in source tokens plus supplied inventory,
/// never the Cartesian domain of possible raw spans or span pairs.
#[derive(Debug, Clone)]
pub struct GpuSamplingSource {
    starts: Tensor<2, Int>,
    ends: Tensor<2, Int>,
    next_covered: Tensor<2, Int>,
    documents: Tensor<2, Int>,
    owner_documents: Tensor<2, Int>,
    row_offsets: Tensor<2, Int>,
    source_rows: Tensor<1, Int>,
    owner_token_geometry: Tensor<2, Int>,
    supplied_addresses: Option<Tensor<3, Int>>,
    supplied_lengths: Option<Tensor<1, Int>>,
    boundary_values: Tensor<1, Int>,
    boundary_aliases: Tensor<3, Int>,
    owner_boundary_ranges: Tensor<2, Int>,
    source_aliases:Tensor<3,Int>,
    max_aliases: usize,
    canonical_width:usize,
    batch: usize,
    queries: usize,
    width: usize,
}

/// One original scalar-query evaluation, including its exact finite-roundoff
/// provenance. Compute scalar-chain coefficients from `log_probability`, then
/// request flows without reevaluating byte heads, aliases, or scalar likelihoods.
#[derive(Debug)]
pub struct RawTupleFlowQuery {
    pub log_probability:Tensor<1>,
    prepared:PreparedSharedRoot,
    no_relation:usize,
    tiles:Vec<RawTupleFlowTile>,
}
#[derive(Debug)]
struct RawTupleFlowTile {
    range:std::ops::Range<usize>,
    owners:Tensor<1,Int>,
    relations:Tensor<1,Int>,
    roles:[TensorEventRole;2],
    valid:Tensor<1,Bool>,
    informative:Tensor<1,Bool>,
    roundoff:Tensor<1,Bool>,
}
impl RawTupleFlowQuery {
    /// Seeds are LOG nonnegative reward/penalty coefficients; -inf is zero.
    /// `None` requires a host-proven identically zero coefficient.
    pub fn circuit_flows(&self,log_reward:Option<&Tensor<1>>,log_penalty:Option<&Tensor<1>>)->LogCircuitFlows {
        for value in [log_reward,log_penalty].into_iter().flatten() {assert_eq!(value.dims(),self.log_probability.dims());}
        let mut flows=LogCircuitFlows::zero(&self.log_probability.clone().inner().device(),self.prepared.intrinsic_states());
        if log_reward.is_none()&&log_penalty.is_none() {return flows;}
        for tile in &self.tiles {
            let reward=log_reward.map(|value|value.clone().slice([tile.range.clone()]));
            let penalty=log_penalty.map(|value|value.clone().slice([tile.range.clone()]));
            flows=flows.add(self.prepared.tensor_event_flows(&tile.owners,&tile.relations,&tile.roles,&tile.valid,&tile.informative,
                &tile.roundoff,self.no_relation,reward.as_ref(),penalty.as_ref()));
        }
        flows
    }
}

impl GpuSamplingSource {
    pub fn new(context: &SourcePointerContext, supplied: Option<&[Vec<Vec<[usize; 4]>>]>) -> Result<Self, String> {
        let [batch, queries, width] = context.outside.dims();
        let device = context.values.clone().inner().device();
        if width != context.none + 1 { return Err("GPU sampling source width differs from pointer context".into()); }
        let raw = |value: usize| i64::try_from(value).map_err(|_| "source raw offset exceeds I64".to_string());
        let mut starts = vec![-1i64; batch * width];
        let mut ends = starts.clone();
        let mut next = vec![i64::MAX; batch * width];
        let mut documents = vec![-1i32; batch * width];
        for row in 0..batch {
            let mut coverage = vec![Vec::<(i64, i64)>::new(); context.document_ranges[row].len()];
            for metadata in context.token_offsets[row].iter().flatten() {
                coverage[metadata.document].push((raw(metadata.start)?, raw(metadata.end)?));
            }
            for ranges in &mut coverage {
                ranges.sort_unstable();
                let mut merged: Vec<(i64, i64)> = Vec::with_capacity(ranges.len());
                for &(start, end) in ranges.iter() {
                    if let Some(last) = merged.last_mut().filter(|last| start <= last.1) { last.1 = last.1.max(end); }
                    else { merged.push((start, end)); }
                }
                *ranges = merged;
            }
            for (token, metadata) in context.token_offsets[row].iter().enumerate() {
                let Some(metadata) = metadata else { continue; };
                let at = row * width + token;
                starts[at] = raw(metadata.start)?;
                ends[at] = raw(metadata.end)?;
                documents[at] = i32::try_from(metadata.document).map_err(|_| "source document exceeds I32".to_string())?;
                let ranges = &coverage[metadata.document];
                let after = ranges.partition_point(|&(_, end)| end <= ends[at]);
                if let Some(&(start, _)) = ranges.get(after) { next[at] = start.max(ends[at]); }
            }
        }
        let mut boundary_values = Vec::new();
        let mut boundary_aliases = Vec::<Vec<[i32;2]>>::new();
        let mut boundary_ranges = Vec::with_capacity(batch);
        let mut source_aliases=vec![-1i32;batch*width*context.byte_classes];
        for row in 0..batch {
            let mut by_document = vec![std::collections::BTreeMap::<i64,Vec<[i32;2]>>::new(); context.document_ranges[row].len()];
            for (token, metadata) in context.token_offsets[row].iter().enumerate() {
                let Some(metadata) = metadata else { continue; };
                for &byte in &metadata.valid_offsets {
                    by_document[metadata.document].entry(raw(metadata.start + byte)?).or_default().push([
                        i32::try_from(token).map_err(|_|"source token exceeds I32".to_string())?,
                        i32::try_from(byte).map_err(|_|"source byte displacement exceeds I32".to_string())?]);
                }
            }
            let mut ranges = Vec::with_capacity(by_document.len());
            for boundaries in by_document {
                let first = boundary_values.len();
                for (value,aliases) in boundaries {
                    let boundary=i32::try_from(boundary_values.len()).map_err(|_|"source boundary index exceeds I32".to_string())?;
                    for &[token,byte] in &aliases {
                        source_aliases[(row*width+token as usize)*context.byte_classes+byte as usize]=boundary;
                    }
                    boundary_values.push(value);boundary_aliases.push(aliases);
                }
                ranges.push([i32::try_from(first).map_err(|_|"source boundary index exceeds I32".to_string())?,
                    i32::try_from(boundary_values.len()).map_err(|_|"source boundary index exceeds I32".to_string())?]);
            }
            boundary_ranges.push(ranges);
        }
        let max_aliases = boundary_aliases.iter().map(Vec::len).max().unwrap_or(0).max(1);
        if boundary_values.is_empty() { boundary_values.push(i64::MAX); boundary_aliases.push(Vec::new()); }
        let mut alias_addresses = vec![-1i32; boundary_values.len() * max_aliases * 2];
        for (boundary, aliases) in boundary_aliases.iter().enumerate() {
            for (rank, alias) in aliases.iter().enumerate() {
                alias_addresses[(boundary * max_aliases + rank) * 2..(boundary * max_aliases + rank + 1) * 2].copy_from_slice(alias);
            }
        }
        let document_monotone = context.document_ranges.iter().enumerate().map(|(row,ranges)|
            ranges.iter().enumerate().map(|(document,&(first,last))| {
                let mut previous: Option<(usize,usize)> = None;
                for token in first..=last {
                    let Some(offset) = context.token_offsets[row][token].as_ref() else { return false; };
                    if offset.document != document || previous.is_some_and(|(start,end)|offset.start<start || offset.end<end) {
                        return false;
                    }
                    previous = Some((offset.start,offset.end));
                }
                true
            }).collect::<Vec<_>>()).collect::<Vec<_>>();
        let mut owner_boundary_ranges = Vec::with_capacity(batch * queries * 2);
        let mut owner_documents = Vec::with_capacity(batch * queries);
        let mut row_offsets = Vec::with_capacity(batch * queries);
        let mut source_rows = Vec::with_capacity(batch * queries);
        let mut owner_token_geometry = Vec::with_capacity(batch * queries * 4);
        for row in 0..batch { for query in 0..queries {
            owner_documents.push(match context.slot_documents[row][query] {
                Some(document) => i32::try_from(document).map_err(|_| "source document exceeds I32".to_string())?,
                None => -1,
            });
            owner_boundary_ranges.extend(context.slot_documents[row][query].map_or([0,0], |doc|boundary_ranges[row][doc]));
            if let Some(document) = context.slot_documents[row][query] {
                let (first, last) = context.document_ranges[row][document];
                owner_token_geometry.extend([
                    i32::try_from(first).map_err(|_|"source token boundary exceeds I32".to_string())?,
                    i32::try_from(last+1).map_err(|_|"source token boundary exceeds I32".to_string())?,
                    i32::from(document_monotone[row][document]),owner_documents[row*queries+query]]);
            } else { owner_token_geometry.extend([-1,-1,0,-1]); }
            row_offsets.push(i32::try_from(row * width).map_err(|_| "source tensor index exceeds I32".to_string())?);
            source_rows.push(i32::try_from(row).map_err(|_| "source row exceeds I32".to_string())?);
        }}
        let (supplied_addresses, supplied_lengths) = if let Some(supplied) = supplied {
            if supplied.len() != batch || supplied.iter().enumerate().any(|(row, docs)| docs.len() != context.document_ranges[row].len()) {
                return Err("supplied GPU inventory differs from source documents".into());
            }
            // Match the circuit inventory's canonical rank, including distinct
            // legal pointer representations of one raw interval.
            let mut inventory = supplied.to_vec();
            for docs in &mut inventory { for spans in docs { spans.sort_unstable(); spans.dedup(); } }
            let maximum = inventory.iter().flat_map(|docs| docs.iter().map(Vec::len)).max().unwrap_or(0).max(1);
            let mut bytes = vec![-1i32; batch * queries * maximum * 4];
            let mut lengths = vec![0i32; batch*queries];
            for row in 0..batch { for query in 0..queries {
                let Some(document) = context.slot_documents[row][query] else { continue; };
                lengths[row*queries+query] = i32::try_from(inventory[row][document].len())
                    .map_err(|_|"supplied inventory length exceeds I32".to_string())?;
                for (rank, span) in inventory[row][document].iter().enumerate() {
                    for side in 0..4 {
                        bytes[((row * queries + query) * maximum + rank) * 4 + side] =
                            i32::try_from(span[side]).map_err(|_| "supplied pointer address exceeds I32".to_string())?;
                    }
                }
            }}
            (Some(int(bytes, [batch * queries, maximum, 4], &device)), Some(int(lengths, [batch*queries], &device)))
        } else { (None, None) };
        let boundary_count = boundary_values.len();
        let integers = |values: Vec<i64>| Tensor::<2, Int>::from_data(TensorData::new(values, [batch, width]), (&device, DType::I64));
        let canonical_width=boundary_ranges.iter().flatten().map(|range|(range[1]-range[0]) as usize+2).max().unwrap_or(2);
        Ok(Self { starts: integers(starts), ends: integers(ends), next_covered: integers(next),
            documents: int(documents, [batch, width], &device),
            owner_documents: int(owner_documents, [batch * queries, 1], &device),
            row_offsets: int(row_offsets, [batch * queries, 1], &device),
            source_rows: int(source_rows, [batch * queries], &device), supplied_addresses, supplied_lengths,
            owner_token_geometry: int(owner_token_geometry, [batch * queries, 4], &device),
            boundary_aliases: int(alias_addresses, [boundary_count, max_aliases, 2], &device),
            owner_boundary_ranges: int(owner_boundary_ranges, [batch * queries, 2], &device),
            source_aliases:int(source_aliases,[batch,width,context.byte_classes],&device),
            boundary_values: Tensor::from_data(TensorData::new(boundary_values, [boundary_count]), (&device, DType::I64)),
            max_aliases,canonical_width,batch,queries,width })
    }

    pub fn canonical_byte_evidence(&self,log_weights:Tensor<3>)->CanonicalByteEvidence {
        let [owners,fields,support]=log_weights.dims();
        assert_eq!([owners,fields],[self.batch*self.queries,4]);
        assert!(support>=self.canonical_width,"canonical evidence includes every boundary, NONE and inactive");
        CanonicalByteEvidence {log_weights,source_aliases:self.source_aliases.clone(),owner_ranges:self.owner_boundary_ranges.clone()}
    }

    /// Draw a whole document, including EMPTY, NONE and non-emittable spans.
    /// This is the reverse/completion law, not a positive output proposal.
    pub fn sample_joint(&self,prepared:&PreparedSharedRoot,projection:&GpuByteProjection,context:&SourcePointerContext,
        evidence:Option<&CanonicalByteEvidence>,document_uniforms:&Tensor<2>,slot_uniforms:&Tensor<3>,
        byte_uniforms:&Tensor<4>,no_relation:usize)->GpuJointSample {
        let draws=prepared.sample_stratified(document_uniforms,slot_uniforms,1);
        self.sample_joint_bytes(&draws,projection,context,byte_uniforms,evidence,no_relation)
    }

    /// Complete a previously drawn shared-root token assignment without any
    /// emitted-span rule. EMPTY integrates its endpoint encodings and maps to
    /// the single inactive outcome; positive NONE has its own deterministic byte.
    pub fn sample_joint_bytes(&self,draws:&CircuitSamples,projection:&GpuByteProjection,context:&SourcePointerContext,
        byte_uniforms:&Tensor<4>,evidence:Option<&CanonicalByteEvidence>,no_relation:usize)->GpuJointSample {
        let [batch,queries,samples,fields]=draws.values.dims();
        assert_eq!(samples,1);
        let owners=batch*queries;
        let coordinates=draws.values.clone().inner().reshape([owners,samples,fields]);
        let empty=coordinates.clone().slice([0..owners,0..samples,0..1]).equal_elem(no_relation as i64);
        let (bytes,reasons)=self.draw_bytes(draws,projection,context,byte_uniforms,evidence);
        let relation=coordinates.clone().slice([0..owners,0..samples,0..1]);
        let endpoints=coordinates.slice([0..owners,0..samples,1..5])
            .mask_fill(empty.clone().expand([owners,samples,4]),context.none as i64);
        let valid=draws.valid.clone().inner().reshape([owners,samples])
            .bool_and(reasons.equal_elem(0).bool_or(empty.clone().reshape([owners,samples])));
        GpuJointSample {tokens:Tensor::cat(vec![relation,endpoints],2).reshape([batch,queries,samples,fields]),
            bytes:bytes.mask_fill(empty.expand([owners,samples,4]),0),valid:valid.reshape([batch,queries,samples])}
    }

    /// Complete only the M structured token tuples, not the full raw domain.
    /// Byte evidence is canonical `[owners,4,Nmax]`; uniforms are `[B,Q,M,4]`.
    /// Proposed mode draws local bytes conditional on sampled token addresses;
    /// invalid or incoherent intervals are rejected, never projected to a span.
    /// Thus this is a masked proposal, not sampling from a globally normalized
    /// legal-raw-tuple conditional. Supplied mode uses the circuit's exact span
    /// identities, with no second independent byte draw.
    /// Exact-zero byte evidence leaves unsupported token draws invalid; it
    /// never creates fallback byte support.
    pub fn sample(&self, draws: &CircuitSamples, projection: &GpuByteProjection, context: &SourcePointerContext,
        byte_uniforms: &Tensor<4>, byte_log_weights: Option<&CanonicalByteEvidence>) -> GpuTupleProposals {
        let [batch,queries,samples,_]=draws.values.dims();
        let coordinates=draws.values.clone().inner().reshape([batch*queries,samples,5]);
        let (bytes,reasons)=self.draw_bytes(draws,projection,context,byte_uniforms,byte_log_weights);
        self.validate_endpoints(coordinates,bytes,reasons,context)
    }

    fn draw_bytes(&self,draws:&CircuitSamples,projection:&GpuByteProjection,context:&SourcePointerContext,
        byte_uniforms:&Tensor<4>,byte_log_weights:Option<&CanonicalByteEvidence>)->(Tensor<3,Int>,Tensor<2,Int>) {
        let [batch, queries, samples, fields] = draws.values.dims();
        assert_eq!([batch, queries, fields], [self.batch, self.queries, 5]);
        assert_eq!(byte_uniforms.dims(), [batch, queries, samples, 4]);
        let owners = batch * queries;
        let count = owners * samples;
        let classes = context.byte_classes;
        let device = context.values.clone().inner().device();
        if let Some(weights)=byte_log_weights {assert_eq!(&weights.log_weights.dims()[..2],&[owners,4]);}
        let coordinates = draws.values.clone().inner().reshape([owners, samples, 5]);
        if count == 0 {
            return (Tensor::zeros([owners,samples,4],&device),
                draws.valid.clone().inner().bool_not().int().reshape([owners,samples])*4);
        }
        assert_eq!(self.supplied_addresses.is_some(), draws.supplied_span_indices.is_some(), "supplied circuit/sample source modes must agree");
        assert_eq!(projection.query.dims(), [4,owners,classes]);
        assert_eq!(projection.source.dims(), [batch,self.width,classes]);
        let projected_queries = projection.query.clone().inner();
        let source_logits = projection.source.clone().inner().reshape([batch*self.width,classes]);
        let byte_rows = byte_tile_rows(classes);
        let mut reasons = draws.valid.clone().inner().bool_not().int().reshape([owners, samples, 1]) * 4;
        let mut bytes = Vec::with_capacity(4);
        for field in 0..4 {
            let byte = if let (Some(table), Some(indices)) = (&self.supplied_addresses, &draws.supplied_span_indices) {
                let rank = indices.clone().inner().reshape([owners, samples, 2]).slice([0..owners, 0..samples, field / 2..field / 2 + 1]);
                let maximum = table.dims()[1];
                let bad_rank = rank.clone().lower_elem(0).bool_or(rank.clone().greater_equal_elem(maximum as i64));
                reasons = reject(reasons, bad_rank.clone(), 3);
                table.clone().slice([0..owners, 0..maximum, field % 2 + 2..field % 2 + 3])
                    .gather(1, rank.mask_fill(bad_rank, 0)).reshape([count, 1])
            } else {
                let token = coordinates.clone().slice([0..owners, 0..samples, field + 1..field + 2]);
                let bad_token = token.clone().lower_elem(0).bool_or(token.clone().greater_elem(context.none as i64));
                let safe_token = token.mask_fill(bad_token, context.none as i64).reshape([owners, samples]);
                let source = (safe_token + self.row_offsets.clone()).reshape([count]);
                let uniform = byte_uniforms.clone().inner().reshape([owners, samples, 4])
                    .slice([0..owners, 0..samples, field..field + 1]).reshape([count]);
                let supported_uniform = uniform.clone().greater_equal_elem(0.0).bool_and(uniform.clone().lower_elem(1.0));
                reasons = reject(reasons, supported_uniform.bool_not().reshape([owners, samples, 1]), 1);
                let query = projected_queries.clone().slice([field..field+1,0..owners,0..classes]).reshape([owners,classes]);
                let mut choices = Vec::with_capacity(count.div_ceil(byte_rows));
                for first in (0..count).step_by(byte_rows) {
                    let end = (first + byte_rows).min(count);
                    let rows = end - first;
                    let owner = Tensor::<1, Int>::arange(first as i64..end as i64, &device) / samples as i32;
                    let source = source.clone().slice([first..end]);
                    let outside = context.byte_outside.clone().inner().reshape([batch*self.width,classes]).select(0,source.clone());
                    let logits = (query.clone().select(0,owner.clone())+source_logits.clone().select(0,source.clone())).mask_fill(outside.clone(),f32::NEG_INFINITY);
                    let logits = if let Some(weights) = byte_log_weights {
                        (byte_log_probs(logits)+weights.without_autodiff().selected_log_weights(owner,source.clone(),field))
                            .mask_fill(outside,f32::NEG_INFINITY)
                    } else { logits };
                    choices.push(crate::byte_contraction::selected_byte_choices(byte_log_probs(logits).exp(),
                        uniform.clone().slice([first..end]), Tensor::<1, Int>::arange(0..rows as i64, &device)));
                }
                Tensor::cat(choices, 0).reshape([count, 1])
            };
            reasons=reject(reasons,byte.clone().lower_elem(0).reshape([owners,samples,1]),1);
            bytes.push(byte.reshape([owners, samples, 1]));
        }
        (Tensor::cat(bytes,2),reasons.reshape([owners,samples]))
    }

    /// Validate exact proposed endpoints, including independently selected
    /// modal fields. Each role requires increasing raw boundaries, independently
    /// of token-index order. Illegal UTF-8/document/inventory choices stay invalid, never repaired.
    pub fn from_endpoints(&self, coordinates: Tensor<3, Int>, byte_offsets: Tensor<3, Int>,
        valid: Tensor<2, Bool>, context: &SourcePointerContext) -> GpuTupleProposals {
        self.validate_endpoints(coordinates, byte_offsets, valid.inner().bool_not().int() * 4, context)
    }

    fn validate_endpoints(&self, coordinates: Tensor<3, Int>, byte_offsets: Tensor<3, Int>,
        reasons: Tensor<2, Int>, context: &SourcePointerContext) -> GpuTupleProposals {
        let [owners, samples, fields] = coordinates.dims();
        assert_eq!(owners, self.batch * self.queries);
        assert_eq!(fields, 5);
        assert_eq!(byte_offsets.dims(), [owners, samples, 4]);
        assert_eq!(reasons.dims(), [owners, samples]);
        let coordinates = coordinates.inner();
        let byte_offsets = byte_offsets.inner();
        let mut reasons = reasons.inner().reshape([owners, samples, 1]);
        let count = owners * samples;
        let device = context.values.clone().inner().device();
        if count == 0 {
            return GpuTupleProposals { coordinates, byte_offsets,
                raw_spans: Tensor::<3, Int>::zeros([owners, samples, 4], &device).cast(IntDType::I64),
                valid: reasons.clone().equal_elem(0).reshape([owners, samples]),
                rejection_reasons: reasons.reshape([owners, samples]) };
        }
        let classes = context.byte_classes;
        let mut raw = Vec::with_capacity(4);
        let mut coverage = Vec::with_capacity(4);
        for field in 0..4 {
            let token = coordinates.clone().slice([0..owners, 0..samples, field + 1..field + 2]);
            let bad_token = token.clone().lower_elem(0).bool_or(token.clone().greater_equal_elem(context.none as i64));
            reasons = reject(reasons, bad_token.clone(), 1);
            let safe_token = token.mask_fill(bad_token, context.none as i64).reshape([owners, samples]);
            let source = (safe_token + self.row_offsets.clone()).reshape([count]);
            let byte = byte_offsets.clone().slice([0..owners, 0..samples, field..field + 1]).reshape([count, 1]);
            let bad_byte = byte.clone().lower_elem(0).bool_or(byte.clone().greater_equal_elem(classes as i64));
            reasons = reject(reasons, bad_byte.clone().reshape([owners, samples, 1]), 1);
            let safe_byte = byte.mask_fill(bad_byte, 0);
            let outside = context.byte_outside.clone().inner().reshape([self.batch * self.width, classes]).select(0, source.clone()).gather(1, safe_byte.clone());
            let source_document = self.documents.clone().reshape([self.batch * self.width]).select(0, source.clone()).reshape([owners, samples, 1]);
            reasons = reject(reasons, outside.reshape([owners, samples, 1]), 1);
            reasons = reject(reasons, source_document.equal(self.owner_documents.clone().reshape([owners, 1, 1])).bool_not(), 2);
            let start = self.starts.clone().reshape([self.batch * self.width]).select(0, source.clone()).reshape([count, 1]);
            let end = self.ends.clone().reshape([self.batch * self.width]).select(0, source.clone()).reshape([count, 1]);
            let raw_byte = start + safe_byte.cast(IntDType::I64);
            let next = self.next_covered.clone().reshape([self.batch * self.width]).select(0, source).reshape([count, 1]);
            coverage.push(raw_byte.clone().mask_where(raw_byte.clone().greater_equal(end), next).reshape([owners, samples, 1]));
            raw.push(raw_byte.reshape([owners, samples, 1]));
        }
        for role in 0..2 {
            reasons = reject(reasons, raw[role * 2].clone().lower(raw[role * 2 + 1].clone())
                .bool_and(coverage[role * 2].clone().lower(raw[role * 2 + 1].clone())).bool_not(), 2);
            if let Some(inventory) = &self.supplied_addresses {
                let field = role * 2;
                let addresses = Tensor::cat(vec![
                    coordinates.clone().slice([0..owners, 0..samples, field + 1..field + 3]),
                    byte_offsets.clone().slice([0..owners, 0..samples, field..field + 2]),
                ], 2);
                let member = crate::circuit_sample::supplied_membership(inventory.clone(),
                    self.supplied_lengths.as_ref().expect("supplied inventory lengths").clone(),
                    Tensor::<1, Int>::arange(0..owners as i64, &device), addresses);
                reasons = reject(reasons, member.bool_not().reshape([owners, samples, 1]), 3);
            }
        }
        GpuTupleProposals { coordinates, byte_offsets, raw_spans: Tensor::cat(raw, 2),
            valid: reasons.clone().equal_elem(0).reshape([owners, samples]),
            rejection_reasons: reasons.reshape([owners, samples]) }
    }



    /// Attached exact event log probability for arbitrary GPU owner records.
    /// Pool records and separately constructed gold records can use the same
    /// evaluator without inserting gold into the pool. Each raw boundary is
    /// mapped to all source aliases, then each role sums only coherent address
    /// pairs (and supplied-inventory members). No sampled hidden path enters
    /// this likelihood, and no complete candidate record leaves the GPU.
    /// Records may have arbitrary repeated owners and uneven group lengths.
    /// Indexed CUDA transitions read the owner bank without expanding K-by-K
    /// matrices, and their adjoints reduce straight into that bank.
    pub fn raw_event_log_probs(&self, prepared: &PreparedSharedRoot, owners: &Tensor<1, Int>,
        relations: &Tensor<1, Int>, raw_spans: &Tensor<2, Int>, valid: &Tensor<1, Bool>,
        projection: &GpuByteProjection, context: &SourcePointerContext, byte_log_weights: Option<&CanonicalByteEvidence>,
        no_relation: usize) -> Tensor<1> {
        let pairs=self.max_aliases.checked_mul(self.max_aliases).expect("source alias count fits usize");
        self.raw_event_evaluation_core(prepared,owners,relations,raw_spans,valid,projection,context,byte_log_weights,
            no_relation,prepared.tensor_event_tile_rows(pairs),true,false).0.expect("requested raw log probabilities")
    }

    /// Root-only matching uses the same alias contraction without materializing
    /// scalar likelihoods, document-cavity collapse or NLL roundoff outputs.
    pub fn raw_event_root_log_ratios(&self,prepared:&PreparedSharedRoot,owners:&Tensor<1,Int>,
        relations:&Tensor<1,Int>,raw_spans:&Tensor<2,Int>,valid:&Tensor<1,Bool>,projection:&GpuByteProjection,
        context:&SourcePointerContext,byte_log_weights:Option<&CanonicalByteEvidence>,no_relation:usize)->Tensor<2> {
        let pairs=self.max_aliases.checked_mul(self.max_aliases).expect("source alias count fits usize");
        self.raw_event_evaluation_core(prepared,owners,relations,raw_spans,valid,projection,context,byte_log_weights,
            no_relation,prepared.tensor_event_tile_rows(pairs),false,true).1.expect("requested raw root ratios")
    }

    fn raw_event_evaluation_core(&self,prepared:&PreparedSharedRoot,owners:&Tensor<1,Int>,relations:&Tensor<1,Int>,
        raw_spans:&Tensor<2,Int>,valid:&Tensor<1,Bool>,projection:&GpuByteProjection,context:&SourcePointerContext,
        byte_log_weights:Option<&CanonicalByteEvidence>,no_relation:usize,tile_rows:usize,retain_log_probs:bool,retain_root_ratios:bool)
        ->(Option<Tensor<1>>,Option<Tensor<2>>) {
        let count=owners.dims()[0];
        if count==0 {return (retain_log_probs.then(||Tensor::zeros([0],&projection.query.device())),
            retain_root_ratios.then(||Tensor::zeros([0,prepared.root_states()],&projection.query.device())));}
        let tiles=count.div_ceil(tile_rows);let mut output=retain_log_probs.then(||Vec::with_capacity(tiles));
        let mut roots=retain_root_ratios.then(||Vec::with_capacity(tiles));
        self.raw_event_tiles(owners,relations,raw_spans,valid,projection,context,byte_log_weights,no_relation,tile_rows,
            |first_record,last_record,owner,role_data| {
                let (log_probs,root_log_ratios)=prepared.tensor_event_evaluation(owner,
                    &relations.clone().slice([first_record..last_record]),role_data,
                    &valid.clone().slice([first_record..last_record]),no_relation,retain_log_probs,retain_root_ratios);
                if let (Some(output),Some(values))=(&mut output,log_probs){output.push(values);}
                if let (Some(roots),Some(values))=(&mut roots,root_log_ratios){roots.push(values);}
            });
        (output.map(|values|Tensor::cat(values,0)),roots.map(|values|Tensor::cat(values,0)))
    }

    /// Reuse exactly the likelihood's canonical alias and supplied-pair metadata.
    fn raw_event_tiles(&self,owners:&Tensor<1,Int>,relations:&Tensor<1,Int>,raw_spans:&Tensor<2,Int>,valid:&Tensor<1,Bool>,
        projection:&GpuByteProjection,context:&SourcePointerContext,byte_log_weights:Option<&CanonicalByteEvidence>,
        no_relation:usize,tile_rows:usize,mut consume:impl FnMut(usize,usize,&Tensor<1,Int>,&[TensorEventRole;2])) {
        let count=owners.dims()[0];
        assert!(tile_rows>0);
        let aliases=self.max_aliases;let pairs=aliases.checked_mul(aliases).expect("source alias count fits usize");
        let device=projection.query.device();
        dre_core::profile::phase_counts("raw_alias_work",&[
            ("records",count as u64),("alias_capacity",aliases as u64),
            ("endpoint_capacity",(count as u64)*4*(aliases as u64)),
            ("coherent_pair_capacity",(count as u64)*2*(pairs as u64)),
            ("end_transition_capacity",(count as u64)*2*(aliases as u64))]);
        let addressing_phase=dre_core::profile::phase("raw_event.alias_metadata",||device.clone());
        let addressed=crate::circuit_byte_aliases::aliases(self.boundary_values.clone(),self.boundary_aliases.clone(),
            self.owner_boundary_ranges.clone(),owners.clone(),raw_spans.clone());
        let point_count=count.checked_mul(4).and_then(|value|value.checked_mul(aliases)).expect("byte point count fits usize");
        let point_owners=owners.clone().reshape([count,1,1]).expand([count,4,aliases]).reshape([point_count]);
        let point_fields=Tensor::<1,Int>::arange(0..4,&device).reshape([1,4,1]).expand([count,4,aliases]).reshape([point_count]);
        let tokens=addressed.clone().slice([0..count,0..4,0..aliases,0..1]).reshape([point_count]);
        let bytes=addressed.clone().slice([0..count,0..4,0..aliases,1..2]).reshape([point_count]);
        let point_live=valid.clone().bool_and(relations.clone().not_equal_elem(no_relation as i64))
            .reshape([count,1,1]).expand([count,4,aliases]).reshape([point_count]);
        drop(addressing_phase);
        let byte_bank={
            let _phase=dre_core::profile::phase("raw_event.byte_conditioning",||device.clone());
            projection.point_log_probs(context,point_owners,point_fields,tokens,bytes,point_live,byte_log_weights)
                .reshape([count,4,aliases])
        };
        let _contraction_phase=dre_core::profile::phase("raw_event.role_contraction",||device.clone());
        for first_record in (0..count).step_by(tile_rows) {
            let last_record=(first_record+tile_rows).min(count);let rows=last_record-first_record;
            let owner=owners.clone().slice([first_record..last_record]);
            let raw=raw_spans.clone().slice([first_record..last_record]);
            let points:[Tensor<3,Int>;4]=std::array::from_fn(|field|addressed.clone()
                .slice([first_record..last_record,field..field+1,0..aliases,0..2]).reshape([rows,aliases,2]));
            let byte_logs:[Tensor<2>;4]=std::array::from_fn(|field|byte_bank.clone()
                .slice([first_record..last_record,field..field+1,0..aliases]).reshape([rows,aliases]));
            let positive=valid.clone().slice([first_record..last_record])
                .bool_and(relations.clone().slice([first_record..last_record]).not_equal_elem(no_relation as i64));
            let role_data:[TensorEventRole;2]=std::array::from_fn(|role| {
                let endpoint=|field:usize,side:usize|points[field].clone().slice([0..rows,0..aliases,side..side+1]).reshape([rows,aliases]);
                let pair_start=|value:Tensor<2,Int>|value.unsqueeze_dim::<3>(2).expand([rows,aliases,aliases]).reshape([rows,pairs]);
                let pair_end=|value:Tensor<2,Int>|value.unsqueeze_dim::<3>(1).expand([rows,aliases,aliases]).reshape([rows,pairs]);
                let start_tokens=endpoint(role*2,0);let end_tokens=endpoint(role*2+1,0);
                let a=pair_start(start_tokens.clone());let b=pair_end(end_tokens.clone());
                let ab=pair_start(endpoint(role*2,1));let bb=pair_end(endpoint(role*2+1,1));
                let mut supported=a.clone().greater_equal_elem(0).bool_and(b.clone().greater_equal_elem(0))
                    .bool_and(raw.clone().slice([0..rows,role*2..role*2+1]).lower(raw.clone().slice([0..rows,role*2+1..role*2+2])))
                    .bool_and(positive.clone().reshape([rows,1]).expand([rows,pairs]));
                if let Some(inventory)=&self.supplied_addresses {
                    let address=Tensor::cat(vec![a.clone().unsqueeze_dim::<3>(2),b.clone().unsqueeze_dim::<3>(2),
                        ab.unsqueeze_dim::<3>(2),bb.unsqueeze_dim::<3>(2)],2);
                    let member=crate::circuit_sample::supplied_membership(inventory.clone(),
                        self.supplied_lengths.as_ref().expect("supplied inventory lengths").clone(),owner.clone(),address);
                    supported=supported.bool_and(member);
                }
                let factors=(byte_logs[role*2].clone().unsqueeze_dim::<3>(2)
                    +byte_logs[role*2+1].clone().unsqueeze_dim::<3>(1)).reshape([rows,pairs])
                    .mask_fill(supported.clone().bool_not(),f32::NEG_INFINITY);
                TensorEventRole{tokens:Tensor::stack(vec![start_tokens,end_tokens],2),log_factors:factors,supported}
            });
            consume(first_record,last_record,&owner,&role_data);
        }
    }

    /// Retain the actual scalar evaluation for subsequent objective-chain seeds.
    pub(crate) fn raw_event_query(&self,prepared:&PreparedSharedRoot,owners:&Tensor<1,Int>,
        relations:&Tensor<1,Int>,raw_spans:&Tensor<2,Int>,valid:&Tensor<1,Bool>,projection:&GpuByteProjection,
        context:&SourcePointerContext,byte_log_weights:Option<&CanonicalByteEvidence>,no_relation:usize,
        informative:&Tensor<1,Bool>)->RawTupleFlowQuery {
        let count=owners.dims()[0];let device=projection.query.device();
        if count==0 {return RawTupleFlowQuery {log_probability:Tensor::zeros([0],&device),
            prepared:prepared.without_autodiff(),no_relation,tiles:Vec::new()};}
        let pairs=self.max_aliases.checked_mul(self.max_aliases).expect("source alias count fits usize");
        let mut output=Vec::new();let mut tiles=Vec::new();
        self.raw_event_tiles(owners,relations,raw_spans,valid,projection,context,byte_log_weights,no_relation,prepared.tensor_event_tile_rows(pairs),
            |first,last,owner,roles| {
                let relations=relations.clone().slice([first..last]);let valid=valid.clone().slice([first..last]);
                let (probability,_,roundoff)=prepared.tensor_event_evaluation_with_roundoff(owner,&relations,roles,&valid,no_relation,true,false);
                output.push(probability.expect("requested log probabilities"));
                tiles.push(RawTupleFlowTile {range:first..last,owners:owner.clone().inner(),relations:relations.inner(),
                    roles:roles.each_ref().map(|role|TensorEventRole {tokens:role.tokens.clone().inner(),
                        log_factors:role.log_factors.clone().inner(),supported:role.supported.clone().inner()}),
                    valid:valid.inner(),informative:informative.clone().inner().slice([first..last]),
                    roundoff:roundoff.expect("requested scalar roundoff mask").inner()});
            });
        RawTupleFlowQuery {log_probability:Tensor::cat(output,0),prepared:prepared.without_autodiff(),no_relation,tiles}
    }


    /// Find canonical covered tokens without candidate × source-token tensors.
    /// Immutable document metadata selects binary search for monotone starts AND
    /// ends, or an exact GPU local scan for arbitrary nested/zero-width covers.
    /// Results are I32 tokens and I64 displacements; absent spans keep NONE/-1.
    pub fn canonical_span_addresses(&self, raw_spans: &Tensor<3, Int>) -> (Tensor<3, Int>, Tensor<3, Int>) {
        let [owners, _, fields] = raw_spans.dims();
        assert_eq!(owners, self.batch * self.queries);
        assert_eq!(fields, 4);
        assert_eq!(raw_spans.dtype(), DType::I64);
        crate::circuit_sample::canonical_spans(self.starts.clone(), self.ends.clone(), self.documents.clone(),
            self.source_rows.clone(), self.owner_token_geometry.clone(), raw_spans.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{boolean, float, SlotPlan};
    use crate::pointer::SourcePointerDocument;
    use dre_core::DocumentLayout;

    #[test]
    fn unrestricted_completion_keeps_none_incoherent_and_empty_cpu() {
        let device=Device::cpu();
        let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![3]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],
            Tensor::zeros([2],&device)).unwrap();
        let source=GpuSamplingSource::new(&context,None).unwrap();
        let projection=GpuByteProjection::new(&std::array::from_fn(|_|Tensor::zeros([1,3,2],&device)),&context);
        let draws=CircuitSamples {
            values:int(vec![1,2,2,2,2, 1,1,0,1,0, 0,0,1,1,0],[1,3,1,5],&device),
            valid:boolean(vec![true;3],[1,3,1],&device),supplied_span_indices:None,
        };
        let sample=source.sample_joint_bytes(&draws,&projection,&context,&Tensor::zeros([1,3,1,4],&device),None,0);
        assert_eq!(sample.valid.to_data().try_to_vec_as::<bool>().unwrap(),vec![true;3]);
        assert_eq!(sample.tokens.to_data().try_to_vec_as::<i32>().unwrap(),
            vec![1,2,2,2,2, 1,1,0,1,0, 0,2,2,2,2]);
        assert_eq!(sample.bytes.to_data().try_to_vec_as::<i32>().unwrap(),vec![0;12]);
    }

    #[test]
    fn canonical_pair_evidence_shares_overlapping_source_aliases_cpu() {
        let device=Device::cpu();
        let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![1]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(1,2)]}],
            Tensor::zeros([2],&device)).unwrap();
        let source=GpuSamplingSource::new(&context,None).unwrap();
        let evidence=source.canonical_byte_evidence(float((0..20).map(|x|x as f32).collect(),[1,4,5],&device));
        let selected=evidence.selected_log_weights(int(vec![0,0],[2],&device),int(vec![0,1],[2],&device),0)
            .to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(&selected[..3],&[0.0,1.0,2.0]);
        assert_eq!(&selected[3..],&[1.0,2.0,f32::NEG_INFINITY]);
        let none=evidence.selected_log_weights(int(vec![0],[1],&device),int(vec![2],[1],&device),0)
            .to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(none,vec![3.0;3]);
    }

    #[test]
    #[ignore = "CUDA smoke; requires DRE_TEST_GPU=1"]
    fn gpu_raw_proposal_support_masks_and_aliases() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device();
        crate::circuit_message::tests::broadcast_query_vjp_case(&device);
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![3, 1]], 4), &[vec![1, 1]]).unwrap();
        let context = SourcePointerContext::new(&plan, Tensor::zeros([1, 4, 2], &device),
            &[SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "é x", token_offsets: &[(0, 2), (2, 3), (3, 4)] },
              SourcePointerDocument { row: 0, document: 1, first_token: 3, text: "z", token_offsets: &[(0, 1)] }],
            Tensor::zeros([2], &device)).unwrap();
        let source = GpuSamplingSource::new(&context, None).unwrap();
        let draws = CircuitSamples {
            values: int(vec![1,0,0,0,0, 1,0,0,0,0, 1,3,3,0,0, 1,0,0,0,0,
                1,3,3,3,3, 1,4,4,4,4, 1,3,3,3,3, 1,3,3,3,3], [1,2,4,5], &device),
            valid: boolean(vec![true,true,true,true,true,true,false,true], [1,2,4], &device),
            supplied_span_indices: None,
        };
        let uniforms = float(vec![0.1,0.9,0.1,0.9, 0.1,0.1,0.1,0.1, 0.1,0.9,0.1,0.9, f32::NAN,0.9,0.1,0.9,
            0.1,0.9,0.1,0.9, 0.1,0.9,0.1,0.9, 0.1,0.9,0.1,0.9, 0.1,0.9,0.1,0.9], [1,2,4,4], &device);
        let queries = std::array::from_fn(|_| Tensor::zeros([1,2,2], &device));
        let projection = GpuByteProjection::new(&queries,&context);
        let weights=source.canonical_byte_evidence(Tensor::zeros([2,4,source.canonical_width],&device));
        let proposed = source.sample(&draws, &projection, &context, &uniforms, Some(&weights));
        assert_eq!(proposed.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true,false,false,false,true,false,false,true]);
        let raw = proposed.raw_spans.to_data().try_to_vec_as::<i64>().unwrap();
        assert_eq!(&raw[..4], &[0,2,0,2]);
        assert_eq!(&raw[16..20], &[0,1,0,1]);
        assert_eq!(&raw[28..32], &[0,1,0,1]);
        let bytes = proposed.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap();
        assert_eq!(&bytes[..4], &[0,2,0,2], "UTF-8 continuation displacement one has zero support");

        // Two different legal end-token aliases name the same source interval.
        // Supplied mode keeps the circuit's complete-span identity, never a
        // crossed independent start/end or a second random byte selection.
        let inventory = vec![vec![vec![[0,0,0,2], [0,1,0,0]], vec![[3,3,0,1]]]];
        let source = GpuSamplingSource::new(&context, Some(&inventory)).unwrap();
        let draws = CircuitSamples {
            values: int(vec![1,0,0,0,0, 1,0,1,0,1, 1,3,3,3,3, 1,3,3,3,3], [1,2,2,5], &device),
            valid: boolean(vec![true;4], [1,2,2], &device),
            supplied_span_indices: Some(int(vec![0,0, 1,1, 0,0, 1,1], [1,2,2,2], &device)),
        };
        let supplied = source.sample(&draws, &projection, &context, &Tensor::zeros([1,2,2,4], &device), None);
        assert_eq!(supplied.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true,true,true,false]);
        let raw = supplied.raw_spans.to_data().try_to_vec_as::<i64>().unwrap();
        assert_eq!(&raw[..8], &[0,2,0,2,0,2,0,2]);
        assert_eq!(&supplied.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap()[..8], &[0,2,0,2,0,0,0,0]);
        let (tokens, bytes) = source.canonical_span_addresses(&supplied.raw_spans);
        assert_eq!(&tokens.to_data().try_to_vec_as::<i32>().unwrap()[..8], &[0;8]);
        assert_eq!(&bytes.to_data().try_to_vec_as::<i64>().unwrap()[..8], &[0,2,0,2,0,2,0,2]);
        assert!(byte_tile_rows(33)>=8192);
        assert!((2000..=4096).contains(&byte_tile_rows(513)));
        // Dense CPU geometry is only a tiny CUDA oracle. The production GPU
        // primitive handles packed covers without a candidate × token tensor.
        let wide = 1i64<<40;
        let starts = vec![0i64,1,1,5,6,0,1,-1,-1, 0,wide+2,-1,0,4,-1,-1,-1,-1];
        let ends = vec![2i64,3,3,6,6,1,3,-1,-1, wide+4,wide+6,-1,2,5,-1,-1,-1,-1];
        let documents = [0,0,0,0,0,1,1,-1,-1, 0,0,-1,1,1,-1,-1,-1,-1];
        let source_rows = vec![0i32,0,1,1,1];
        let owner_documents = [0,1,0,1,-1];
        let geometry = vec![0,5,1,0, 5,7,1,1, 0,2,1,0, 3,5,1,1, -1,-1,0,-1];
        let spans = vec![
            vec![[1,2,3,5],[1,1,0,0],[-1,-1,-2,1],[5,6,5,7],[7,8,2,6],[2,1,1,0]],
            vec![[0,1,1,3],[0,0,-1,-1],[0,3,3,4],[-1,1,1,1],[2,3,0,2],[4,5,2,2]],
            vec![[wide+1,wide+5,wide+4,wide+6],[wide+2,wide+4,0,0],[-1,-1,wide+6,wide+7],
                [0,wide+6,wide+3,wide+3],[wide+7,wide+8,1,wide+2],[wide+5,wide+6,wide,wide+1]],
            vec![[0,1,4,5],[2,4,1,5],[-1,-1,0,0],[2,5,0,2],[6,7,1,1],[4,4,3,5]],
            vec![[-1,-1,-1,-1],[0,0,0,0],[3,5,7,8],[-1,-1,0,0],[10,11,1,1],[2,2,-1,-1]],
        ];
        let mut expected_tokens = Vec::new();
        let mut expected_bytes = Vec::new();
        for owner in 0..5 { for span in &spans[owner] { for role in 0..2 {
            let (start,end) = (span[role*2],span[role*2+1]);
            let row = source_rows[owner] as usize;
            let mut first = None;
            let mut last = None;
            for token in 0..9 {
                let at = row*9+token;
                if documents[at]==owner_documents[owner] && starts[at]<end && ends[at]>start {
                    first.get_or_insert(token);
                    last = Some(token);
                }
            }
            let (first,last) = (first.unwrap_or(8),last.unwrap_or(8));
            expected_tokens.extend([first as i32,last as i32]);
            expected_bytes.extend([(start-starts[row*9+first]).max(0),(end-starts[row*9+last]).max(0)]);
        }}}
        let raw = spans.iter().flatten().flat_map(|span|span.iter().copied()).collect::<Vec<i64>>();
        let (canonical_tokens,canonical_bytes) = crate::circuit_sample::canonical_spans(
            Tensor::<2,Int>::from_data(TensorData::new(starts,[2,9]),(&device,DType::I64)),
            Tensor::<2,Int>::from_data(TensorData::new(ends,[2,9]),(&device,DType::I64)),
            int(documents.to_vec(),[2,9],&device),int(source_rows,[5],&device),int(geometry,[5,4],&device),
            Tensor::<3,Int>::from_data(TensorData::new(raw,[5,6,4]),(&device,DType::I64)));
        assert_eq!(canonical_tokens.dtype(),DType::I32);
        assert_eq!(canonical_bytes.dtype(),DType::I64);
        assert_eq!(canonical_tokens.to_data().try_to_vec_as::<i32>().unwrap(),expected_tokens);
        assert_eq!(canonical_bytes.to_data().try_to_vec_as::<i64>().unwrap(),expected_bytes);
        // Sorted starts alone are insufficient: [0,4] contains [1,2], followed
        // by a zero-width cover. Source construction must select the exact GPU
        // scan, and empty intervals inside a cover retain the strict predicate.
        let nested_plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![3]],3),&[vec![1]]).unwrap();
        let nested_context = SourcePointerContext::new(&nested_plan,Tensor::zeros([1,3,2],&device),
            &[SourcePointerDocument { row:0,document:0,first_token:0,text:"abcd",token_offsets:&[(0,4),(1,2),(2,2)] }],
            Tensor::zeros([2],&device)).unwrap();
        let nested_source = GpuSamplingSource::new(&nested_context,None).unwrap();
        let nested_raw = Tensor::<3,Int>::from_data(TensorData::new(
            vec![0i64,4,1,2, 1,1,2,2, 2,3,3,4, -1,-1,4,4],[1,4,4]),(&device,DType::I64));
        let (nested_tokens,nested_bytes) = nested_source.canonical_span_addresses(&nested_raw);
        assert_eq!(nested_tokens.to_data().try_to_vec_as::<i32>().unwrap(),
            vec![0,2,0,1, 0,0,0,0, 0,0,0,0, 3,3,3,3]);
        assert_eq!(nested_bytes.to_data().try_to_vec_as::<i64>().unwrap(),
            vec![0,2,1,1, 1,1,2,2, 2,3,3,4, 0,0,5,5]);
        // Compare both new exact raw-event modes against the existing circuit
        // union API on four disjoint complete token aliases plus own EMPTY.
        use crate::joint_circuit::{CircuitEvidence, JointCircuitConfig, JointGoldEvents, SuppliedSpans};
        let model = JointCircuitConfig::new(2).with_states(2).init(&device);
        let evidence = CircuitEvidence::empty(1,2,&device);
        let call = model.call(Tensor::zeros([1,2,2],&device),Tensor::zeros([1,2,2],&device),
            &std::array::from_fn(|_|Tensor::zeros([1,2,5],&device)),&model.endpoint_tables(&context),
            &Tensor::from_data(TensorData::new(vec![1.0f32,0.0,0.0,1.0],[2,2]),&device),
            &crate::joint_circuit::RelationDomains::all_source(&context,2,0),
            &Tensor::ones([1,2],&device),&evidence);
        let root = call.with_document_root(Tensor::zeros([1,2,2],&device),Tensor::zeros([1,2,2,2],&device));
        let gold = JointGoldEvents::from_host(vec![0;4],
            vec![1,0,0,0,0, 1,0,0,0,1, 1,0,1,0,0, 1,0,1,0,1],vec![0;4],vec![true;5],1,&device);
        let empty = JointGoldEvents::from_host(vec![0],vec![0;5],vec![0],vec![true,false,false,false,false],1,&device);
        let other_gold = JointGoldEvents::from_host(vec![1],vec![1,3,3,3,3],vec![0],vec![true;5],1,&device);
        let other_empty = JointGoldEvents::from_host(vec![1],vec![0;5],vec![0],vec![true,false,false,false,false],1,&device);
        let records = Tensor::<2,Int>::from_data(TensorData::new(vec![0i64,2,0,2,0,0,0,0],[2,4]),(&device,DType::I64));
        for supplied_mode in [false,true] {
            let root = if supplied_mode { root.with_supplied_spans(Some(SuppliedSpans::without_byte_evidence(inventory.clone(),
                std::array::from_fn(|_|Tensor::full([1,2,2],0.25f64.ln(),&device)),0))) } else { root.clone() };
            let prepared = root.prepared(&evidence);
            let source = GpuSamplingSource::new(&context,supplied_mode.then_some(inventory.as_slice())).unwrap();
            let expected = if supplied_mode { prepared.event_nll(&gold) } else {
                prepared.event_nll_with_log_factors(&gold,&Tensor::full([4],(1.0f64/16.0).ln(),&device))
            };
            let expected = Tensor::cat(vec![expected,prepared.event_nll(&empty)],0).neg().to_data().try_to_vec_as::<f32>().unwrap();
            let actual=source.raw_event_log_probs(&prepared,&int(vec![0,0],[2],&device),&int(vec![1,0],[2],&device),
                &records,&boolean(vec![true;2],[2],&device),&projection,&context,None,0)
                .to_data().try_to_vec_as::<f32>().unwrap();
            for (&actual,&expected) in actual.iter().zip(expected.iter()) {
                assert!(actual.is_finite() && (actual-expected).abs()<2.0e-5,"raw alias union: {actual} vs {expected}");
            }
            let singleton_tiles=source.raw_event_evaluation_core(&prepared,&int(vec![0,0],[2],&device),&int(vec![1,0],[2],&device),
                &records,&boolean(vec![true;2],[2],&device),&projection,&context,None,0,1,true,false)
                .0.unwrap().to_data().try_to_vec_as::<f32>().unwrap();
            for (&actual,&expected) in singleton_tiles.iter().zip(expected.iter()) {
                assert!((actual-expected).abs()<2.0e-5,"single-record alias tile: {actual} vs {expected}");
            }
            // Arbitrary repeated owners cross tile boundaries without imposing
            // rectangular owner groups or changing logical record order.
            let other_expected = if supplied_mode { prepared.event_nll(&other_gold) } else {
                prepared.event_nll_with_log_factors(&other_gold,&Tensor::full([1],(1.0f64/16.0).ln(),&device))
            };
            let other_expected = Tensor::cat(vec![other_expected,prepared.event_nll(&other_empty)],0).neg()
                .to_data().try_to_vec_as::<f32>().unwrap();
            for (groups, capacity) in [(9,17),(35,161)] {
                let mut grouped_owners = Vec::with_capacity(groups*capacity);
                let mut grouped_relations = Vec::with_capacity(groups*capacity);
                let mut grouped_raw = Vec::with_capacity(groups*capacity*4);
                let mut grouped_expected = Vec::with_capacity(groups*capacity);
                for group in 0..groups { for slot in 0..capacity {
                    let owner = group%2;
                    let empty = slot%3==0;
                    grouped_owners.push(owner as i32);
                    grouped_relations.push(if empty {0}else{1});
                    grouped_raw.extend(if empty {[0i64;4]}else if owner==0 {[0,2,0,2]}else{[0,1,0,1]});
                    grouped_expected.push(if owner==0 {expected[usize::from(empty)]}else{other_expected[usize::from(empty)]});
                }}
                let count = groups*capacity;
                let grouped_raw = Tensor::<2,Int>::from_data(TensorData::new(grouped_raw,[count,4]),(&device,DType::I64));
                let batched=source.raw_event_evaluation_core(&prepared,&int(grouped_owners,[count],&device),
                    &int(grouped_relations,[count],&device),&grouped_raw,&boolean(vec![true;count],[count],&device),
                    &projection,&context,None,0,512,true,false).0.unwrap();
                assert_eq!(batched.dims(),[count]);
                for (actual,expected) in batched.to_data().try_to_vec_as::<f32>().unwrap().into_iter().zip(grouped_expected) {
                    assert!(actual.is_finite() && (actual-expected).abs()<2.0e-5,"multi-owner P{capacity} raw alias union: {actual} vs {expected}");
                }
            }
        }
    }
}
