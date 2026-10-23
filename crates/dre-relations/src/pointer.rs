//! EXP-004: four full-source token boundaries with exact in-piece UTF-8 byte offsets.
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, softmax};
use crate::plan::{SlotPlan, boolean, float, int};
use crate::state::{DenoiseSchedule, SoftState, StepOutput};
use crate::joint_circuit::{CircuitEvidence, CIRCUIT_FIELDS};

pub const SUBJECT_START: usize = 0;
pub const SUBJECT_END: usize = 1;
pub const OBJECT_START: usize = 2;
pub const OBJECT_END: usize = 3;
pub const POINTER_FIELDS: usize = 4;

/// Checks host-built indices before upload; never reads device tensors for diagnostics.
pub(crate) fn debug_assert_index_bounds(indices: &[i32], axis: usize, site: &str) {
    debug_assert!(axis.saturating_sub(1) <= i32::MAX as usize, "{site}: axis {axis} exceeds i32 indexing");
    debug_assert!(indices.iter().all(|&index| index >= 0 && (index as usize) < axis),
        "{site}: an index is outside axis length {axis}: {indices:?}");
}

/// A document's original raw-byte token covers, located inside a physical encoder row.
#[derive(Debug, Clone, Copy)]
pub struct SourcePointerDocument<'a> {
    pub row: usize,
    pub document: usize,
    pub first_token: usize,
    pub text: &'a str,
    pub token_offsets: &'a [(usize, usize)],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceToken {
    pub document: usize,
    pub start: usize,
    pub end: usize,
    pub valid_offsets: Vec<usize>,
}

/// An exact raw boundary: token position in its packed row and byte displacement within its raw cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PointerEndpoint {
    pub token: usize,
    pub byte_offset: usize,
}

/// Source features and legal local byte positions, prepared once and reused by every refinement round.
/// Token values are `[B,T+1,h]`; the final position is NONE. No source-token square is constructed.
#[derive(Debug, Clone)]
pub struct SourcePointerContext {
    /// Source-only features with physical padding selected to zero before arithmetic.
    pub h_final: Tensor<3>,
    pub values: Tensor<3>,
    pub outside: Tensor<3, Bool>,
    pub(crate) query_missing: Tensor<3,Bool>,
    pub prior: Tensor<3>,
    pub byte_outside: Tensor<3, Bool>,
    pub offset_features: Tensor<2>,
    pub token_offsets: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<SourceToken>>>>>,
    pub slot_documents: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,
    pub none: usize,
    pub byte_classes: usize,
    row_offsets: Tensor<2, Int>,
    /// Host-uploaded selection indices reused by every call's retained circuit evidence.
    pub(crate) circuit_retained_roles: Tensor<1, Int>,
    pub(crate) circuit_retained_factors: Tensor<1, Int>,
    /// Original byte covers, including a zero NONE entry, reused by on-device coherence checks.
    raw_token_bounds: Tensor<3, Int>,
    pub(crate) document_ranges: std::sync::Arc<Vec<std::sync::Arc<Vec<(usize, usize)>>>>,
}

/// Deterministic position features have no learned table length and impose no query or byte-offset cap.
pub(crate) fn position_features(position: usize, hidden: usize) -> impl Iterator<Item = f32> {
    (0..hidden).map(move |channel| {
        let angle = position as f64 / 10000.0f64.powf((2 * (channel / 2)) as f64 / hidden as f64);
        if channel % 2 == 0 { angle.sin() as f32 } else { angle.cos() as f32 }
    })
}

/// Execution-only byte-axis bucket; every additional class remains masked for every source token.
pub fn source_byte_bucket(classes: usize) -> usize {
    classes.max(32).checked_next_power_of_two().expect("byte axis fits usize")
}

impl SourcePointerContext {
    pub fn new(plan: &SlotPlan, h_final: Tensor<3>, documents: &[SourcePointerDocument<'_>], none_embedding: Tensor<1>) -> Result<Self, String> {
        Self::new_with_byte_classes(plan, h_final, documents, none_embedding, None)
    }

    pub fn new_padded(plan: &SlotPlan, h_final: Tensor<3>, documents: &[SourcePointerDocument<'_>],
        none_embedding: Tensor<1>, byte_classes: usize) -> Result<Self, String> {
        Self::new_with_byte_classes(plan, h_final, documents, none_embedding, Some(byte_classes))
    }

    fn new_with_byte_classes(plan: &SlotPlan, h_final: Tensor<3>, documents: &[SourcePointerDocument<'_>],
        none_embedding: Tensor<1>, padded_byte_classes: Option<usize>) -> Result<Self, String> {
        let [b, t, h] = h_final.dims();
        if (b, t) != (plan.batch(), plan.tokens()) || none_embedding.dims() != [h] {
            return Err("source pointer feature shape does not match the slot plan".into());
        }
        let device = h_final.device();
        let mut token_offsets = vec![vec![None; t]; b];
        let mut byte_classes = 1;
        for document in documents {
            let Some((first, last)) = plan.try_document_range(document.row, document.document) else {
                return Err("source pointer document is outside the slot plan".into());
            };
            if first != document.first_token || last + 1 - first != document.token_offsets.len() {
                return Err("source pointer token covers do not match the packed document".into());
            }
            for (position, &(start, end)) in document.token_offsets.iter().enumerate() {
                if start > end || document.text.get(start..end).is_none() {
                    return Err("source pointer token cover does not slice original UTF-8 bytes".into());
                }
                let slot = &mut token_offsets[document.row][first + position];
                if slot.is_some() { return Err("repeated source pointer document".into()); }
                let valid_offsets = (start..=end).filter(|&byte| document.text.is_char_boundary(byte)).map(|byte| byte - start).collect();
                *slot = Some(SourceToken {document: document.document, start, end, valid_offsets});
                byte_classes = byte_classes.max(end - start + 1);
            }
        }
        for row in 0..b {
            for document in 0..plan.documents_in_row(row) {
                let (first, last) = plan.document_range(row, document);
                if token_offsets[row][first..=last].iter().any(Option::is_none) {
                    return Err("source pointer document metadata is missing".into());
                }
            }
        }
        if let Some(padded) = padded_byte_classes {
            if padded < byte_classes { return Err("byte padding cannot remove legal source offsets".into()); }
            byte_classes = padded;
        }
        let mut byte_outside = vec![true; b * (t + 1) * byte_classes];
        for row in 0..b {
            for (token, metadata) in token_offsets[row].iter().enumerate() {
                if let Some(metadata) = metadata {
                    for &offset in &metadata.valid_offsets {
                        byte_outside[(row * (t + 1) + token) * byte_classes + offset] = false;
                    }
                }
            }
            byte_outside[(row * (t + 1) + t) * byte_classes] = false;
        }
        let source_missing=boolean(token_offsets.iter().flat_map(|row|row.iter().map(Option::is_none)).collect(),[b,t,1],&device);
        let h_final=h_final.mask_fill(source_missing,0.0);
        let (outside, prior, slot_documents, query_missing) = Self::slot_tensors(plan, &device);
        let row_offsets:Vec<_>=(0..b).map(|row|(row*(t+1)) as i32).collect();
        debug_assert_index_bounds(&row_offsets,b*(t+1),"pointer source row offsets");
        let values = Tensor::cat(vec![h_final.clone(), none_embedding.reshape([1, 1, h]).expand([b, 1, h])], 1);
        let features = (0..byte_classes).flat_map(|position| position_features(position, h)).collect();
        let mut raw_bounds=Vec::with_capacity(b*(t+1)*2);
        for row in &token_offsets {
            for token in row.iter().map(Some).chain(std::iter::once(None)) {
                let (start,end)=token.and_then(Option::as_ref).map_or((0,0),|token|(token.start,token.end));
                for offset in [start,end] {
                    raw_bounds.push(i32::try_from(offset).map_err(|_|"source byte offset exceeds the i32 index range")?);
                }
            }
        }
        let raw_token_bounds=int(raw_bounds,[b,t+1,2],&device);
        Ok(Self {
            h_final,
            values,
            outside,
            query_missing,
            prior,
            byte_outside: boolean(byte_outside, [b, t + 1, byte_classes], &device),
            offset_features: float(features, [byte_classes, h], &device),
            token_offsets: std::sync::Arc::new(token_offsets.into_iter().map(std::sync::Arc::new).collect()),
            slot_documents, none: t, byte_classes,
            row_offsets: int(row_offsets, [b, 1], &device),
            circuit_retained_roles: int(vec![0,1,1,2,2], [CIRCUIT_FIELDS], &device),
            circuit_retained_factors: int(vec![0,1,3,5,7], [CIRCUIT_FIELDS], &device),
            raw_token_bounds,
            document_ranges: std::sync::Arc::new((0..b).map(|row| std::sync::Arc::new(
                (0..plan.documents_in_row(row)).map(|document| plan.document_range(row, document)).collect())).collect()),
        })
    }

    fn slot_tensors(plan: &SlotPlan, device: &Device) -> (Tensor<3, Bool>, Tensor<3>,
        std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,Tensor<3,Bool>) {
        let (b, m, t) = (plan.batch(), plan.slots_per_row(), plan.tokens());
        let mut outside = vec![true; b * m * (t + 1)];
        let mut prior = vec![0.0; b * m * (t + 1)];
        let mut documents = vec![vec![None; m]; b];
        for row in 0..b {
            for slot in 0..m {
                let base = (row * m + slot) * (t + 1);
                let count = if let Some(entry) = plan.slot(row, slot) {
                    documents[row][slot] = Some(entry.document);
                    let (first, last) = plan.document_range(row, entry.document);
                    outside[base + first..=base + last].fill(false);
                    last - first + 2
                } else { 1 };
                outside[base + t] = false;
                for token in 0..=t { if !outside[base + token] { prior[base + token] = 1.0 / count as f32; } }
            }
        }
        let query_missing=boolean(documents.iter().flat_map(|row|row.iter().map(Option::is_none)).collect(),[b,m,1],device);
        (boolean(outside, [b, m, t + 1], device), float(prior, [b, m, t + 1], device),
            std::sync::Arc::new(documents.into_iter().map(std::sync::Arc::new).collect()),query_missing)
    }

    /// Reuses the encoded source and byte metadata for another slot plan over the identical source layout.
    pub fn for_plan(&self, plan: &SlotPlan) -> Result<Self, String> {
        let [b, _, _] = self.values.dims();
        if plan.batch() != b || plan.tokens() != self.none {
            return Err("reused source pointer context must preserve the physical source shape".into());
        }
        for row in 0..b {
            if plan.documents_in_row(row) != self.document_ranges[row].len()
                || self.document_ranges[row].iter().enumerate().any(|(document, &range)| plan.document_range(row, document) != range) {
                return Err("reused source pointer context must preserve every document range".into());
            }
        }
        let (outside, prior, slot_documents, query_missing) = Self::slot_tensors(plan, &self.values.device());
        Ok(Self {h_final: self.h_final.clone(), values: self.values.clone(), outside, prior,
            query_missing,
            byte_outside: self.byte_outside.clone(), offset_features: self.offset_features.clone(),
            token_offsets: self.token_offsets.clone(), slot_documents, none: self.none, byte_classes: self.byte_classes,
            row_offsets: self.row_offsets.clone(), document_ranges: self.document_ranges.clone(),
            circuit_retained_roles:self.circuit_retained_roles.clone(),
            circuit_retained_factors:self.circuit_retained_factors.clone(),
            raw_token_bounds:self.raw_token_bounds.clone()})
    }

    /// Reindex cached source rows for a grouped pair plan; token/document coordinates stay row-local.
    pub fn for_rows_plan(&self,rows:&[usize],plan:&SlotPlan)->Result<Self,String> {
        let batch=self.values.dims()[0];
        if rows.is_empty()||rows.len()!=plan.batch()||rows.iter().any(|&row|row>=batch)||plan.tokens()!=self.none {
            return Err("grouped source pointer rows do not match the slot plan".into());
        }
        for (row,&source) in rows.iter().enumerate() {
            if plan.documents_in_row(row)!=self.document_ranges[source].len()
                ||self.document_ranges[source].iter().enumerate().any(|(document,&range)|plan.document_range(row,document)!=range) {
                return Err("grouped source pointer rows must preserve every document range".into());
            }
        }
        if rows.len()==batch&&rows.iter().copied().eq(0..batch) {return self.for_plan(plan);}
        let device=self.values.device();let count=rows.len();
        let (h_final,values,byte_outside,raw_token_bounds)=if rows.windows(2).all(|pair|pair[1]==pair[0]+1) {
            let range=rows[0]..rows[0]+count;
            (self.h_final.clone().slice([range.clone()]),self.values.clone().slice([range.clone()]),
                self.byte_outside.clone().slice([range.clone()]),self.raw_token_bounds.clone().slice([range]))
        }else {
            let indices=int(rows.iter().map(|&row|row as i32).collect(),[count],&device);
            (self.h_final.clone().select(0,indices.clone()),self.values.clone().select(0,indices.clone()),
                self.byte_outside.clone().select(0,indices.clone()),self.raw_token_bounds.clone().select(0,indices))
        };
        let (outside,prior,slot_documents,query_missing)=Self::slot_tensors(plan,&device);
        Ok(Self {h_final,values,outside,query_missing,prior,byte_outside,
            offset_features:self.offset_features.clone(),
            token_offsets:std::sync::Arc::new(rows.iter().map(|&row|self.token_offsets[row].clone()).collect()),slot_documents,
            none:self.none,byte_classes:self.byte_classes,
            row_offsets:self.row_offsets.clone().slice([0..count]),
            circuit_retained_roles:self.circuit_retained_roles.clone(),circuit_retained_factors:self.circuit_retained_factors.clone(),
            raw_token_bounds,
            document_ranges:std::sync::Arc::new(rows.iter().map(|&row|self.document_ranges[row].clone()).collect())})
    }

    /// A row/query view retains the original physical source axis and document-local raw-byte coordinates.
    pub fn slot_view(&self, row: usize, range: std::ops::Range<usize>) -> Self {
        debug_assert!(row < self.values.dims()[0]);
        debug_assert!(range.start <= range.end && range.end <= self.prior.dims()[1]);
        Self {h_final: self.h_final.clone().slice([row..row + 1]), values: self.values.clone().slice([row..row + 1]),
            outside: self.outside.clone().slice([row..row + 1, range.clone()]),
            query_missing:self.query_missing.clone().slice([row..row+1,range.clone()]),
            prior: self.prior.clone().slice([row..row + 1, range.clone()]),
            byte_outside: self.byte_outside.clone().slice([row..row + 1]), offset_features: self.offset_features.clone(),
            token_offsets: std::sync::Arc::new(vec![self.token_offsets[row].clone()]),
            slot_documents: std::sync::Arc::new(vec![std::sync::Arc::new(self.slot_documents[row][range].to_vec())]),
            none: self.none, byte_classes: self.byte_classes, row_offsets: self.row_offsets.clone().slice([0..1]),
            document_ranges: std::sync::Arc::new(vec![self.document_ranges[row].clone()]),
            circuit_retained_roles:self.circuit_retained_roles.clone(),
            circuit_retained_factors:self.circuit_retained_factors.clone(),
            raw_token_bounds:self.raw_token_bounds.clone().slice([row..row+1])}
    }

    /// Global flat slot indices select one original row's active queries; source token coordinates stay unchanged.
    pub fn compact(&self, row: usize, indices: &Tensor<1, Int>, active: &[usize]) -> Self {
        let [b, m, width] = self.prior.dims();
        debug_assert!(row < b);
        debug_assert!(active.iter().all(|&flat|flat < b*m && flat <= i32::MAX as usize),
            "pointer compact indices must address the original B*Q axis");
        let c = indices.dims()[0];
        assert_eq!(active.len(), c);
        assert!(active.iter().all(|&flat| flat / m == row));
        Self {
            h_final: self.h_final.clone().slice([row..row + 1]),
            values: self.values.clone().slice([row..row + 1]),
            outside: self.outside.clone().reshape([b * m, width]).select(0, indices.clone()).reshape([1, c, width]),
            query_missing:self.query_missing.clone().reshape([b*m,1]).select(0,indices.clone()).reshape([1,c,1]),
            prior: self.prior.clone().reshape([b * m, width]).select(0, indices.clone()).reshape([1, c, width]),
            byte_outside: self.byte_outside.clone().slice([row..row + 1]),
            offset_features: self.offset_features.clone(),
            token_offsets: std::sync::Arc::new(vec![self.token_offsets[row].clone()]),
            slot_documents: std::sync::Arc::new(vec![std::sync::Arc::new(active.iter()
                .map(|&flat| self.slot_documents[row][flat % m]).collect())]),
            none: self.none, byte_classes: self.byte_classes,
            row_offsets: self.row_offsets.clone().slice([0..1]),
            document_ranges: std::sync::Arc::new(vec![self.document_ranges[row].clone()]),
            circuit_retained_roles:self.circuit_retained_roles.clone(),
            circuit_retained_factors:self.circuit_retained_factors.clone(),
            raw_token_bounds:self.raw_token_bounds.clone().slice([row..row+1]),
        }
    }

    pub fn without_autodiff(&self) -> Self {
        let mut context = self.clone();
        context.h_final = self.h_final.clone().inner();
        context.values = self.values.clone().inner();
        context.outside = self.outside.clone().inner();
        context.query_missing=self.query_missing.clone().inner();
        context.prior = self.prior.clone().inner();
        context.byte_outside = self.byte_outside.clone().inner();
        context.offset_features = self.offset_features.clone().inner();
        context.row_offsets = self.row_offsets.clone().inner();
        context.raw_token_bounds=self.raw_token_bounds.clone().inner();
        context.circuit_retained_roles=self.circuit_retained_roles.clone().inner();
        context.circuit_retained_factors=self.circuit_retained_factors.clone().inner();
        context
    }

    pub fn with_autodiff(&self) -> Self {
        let mut context = self.clone();
        context.h_final = self.h_final.clone().autodiff();
        context.values = self.values.clone().autodiff();
        context.outside = self.outside.clone().autodiff();
        context.query_missing=self.query_missing.clone().autodiff();
        context.prior = self.prior.clone().autodiff();
        context.byte_outside = self.byte_outside.clone().autodiff();
        context.offset_features = self.offset_features.clone().autodiff();
        context.row_offsets = self.row_offsets.clone().autodiff();
        context.raw_token_bounds=self.raw_token_bounds.clone().autodiff();
        context.circuit_retained_roles=self.circuit_retained_roles.clone().autodiff();
        context.circuit_retained_factors=self.circuit_retained_factors.clone().autodiff();
        context
    }

    pub fn endpoints(&self, row: usize, document: usize, raw_byte: usize) -> Vec<PointerEndpoint> {
        self.token_offsets.get(row).into_iter().flat_map(|tokens| tokens.iter()).enumerate().filter_map(|(token, metadata)| {
            let metadata = metadata.as_ref()?;
            if metadata.document != document || raw_byte < metadata.start || raw_byte > metadata.end { return None; }
            let byte_offset = raw_byte - metadata.start;
            metadata.valid_offsets.binary_search(&byte_offset).ok().map(|_| PointerEndpoint {token, byte_offset})
        }).collect()
    }

    /// Coherent exact span representations shared by teacher observations and target matching.
    pub fn span_endpoints(&self, row: usize, document: usize, start: usize, end: usize) -> Vec<[PointerEndpoint; 2]> {
        if start >= end { return Vec::new(); }
        let starts = self.endpoints(row, document, start);
        let ends = self.endpoints(row, document, end);
        let mut representations: Vec<_> = starts.into_iter().flat_map(|start|
            ends.iter().copied().filter(move |end| start.token <= end.token).map(move |end| [start, end])).collect();
        representations.sort_unstable();
        representations.dedup();
        representations
    }

    pub fn raw_offset(&self, row: usize, endpoint: PointerEndpoint) -> Option<usize> {
        let token = self.token_offsets.get(row)?.get(endpoint.token)?.as_ref()?;
        token.valid_offsets.binary_search(&endpoint.byte_offset).ok()?;
        Some(token.start + endpoint.byte_offset)
    }

    /// Complete retained-field eligibility without moving any per-call values to the host.
    pub(crate) fn coherent_choices(&self,choices:&Tensor<3,Int>,observed:&Tensor<3>,valid:&Tensor<2>)->Tensor<3> {
        let [b,m,factors]=choices.dims();assert_eq!(factors,11);assert_eq!(observed.dims(),[b,m,4]);
        let width=self.none+1;let positions=b*width;
        // All integer operands share the index dtype of `int(...)` and argmax; mixing an i64 tensor breaks CUDA.
        let values=choices.clone().inner();let outside=self.outside.clone().inner();
        let bounds=self.raw_token_bounds.clone().inner().reshape([positions,2]);
        let bytes=self.byte_outside.clone().inner().reshape([positions*self.byte_classes]);
        let rows=self.row_offsets.clone().inner().unsqueeze_dim::<3>(2);
        let real=valid.clone().inner().greater_elem(0.5).unsqueeze_dim(2);
        let choice=|factor:usize|values.clone().slice([0..b,0..m,factor..factor+1]);
        let source=|tokens:Tensor<3,Int>|(tokens+rows.clone()).reshape([b*m]);
        let cover=|tokens:Tensor<3,Int>|bounds.clone().select(0,source(tokens)).reshape([b,m,2]);
        let endpoint=|factor:usize| {
            let tokens=choice(factor);let offsets=choice(factor+1);
            let byte_index=source(tokens.clone()).mul_scalar(self.byte_classes as i64)+offsets.clone().reshape([b*m]);
            let legal=outside.clone().gather(2,tokens.clone()).bool_not()
                .bool_and(bytes.clone().select(0,byte_index).reshape([b,m,1]).bool_not());
            let raw=cover(tokens.clone()).slice([0..b,0..m,0..1])+offsets.clone();
            let none=tokens.clone().equal_elem(self.none as i64).bool_and(offsets.equal_elem(0));
            (tokens,raw,legal,none)
        };
        let observed=observed.clone().inner().greater_elem(0.5);
        let mut fields=Vec::with_capacity(4);fields.push(real.clone().float());
        for role in 0..2 {
            let first=1+role*4;
            let (start,raw_start,start_legal,start_none)=endpoint(first);
            let (end,raw_end,end_legal,end_none)=endpoint(first+2);
            let both_none=start_none.bool_and(end_none);
            let span=start.not_equal_elem(self.none as i64).bool_and(end.not_equal_elem(self.none as i64))
                .bool_and(start_legal).bool_and(end_legal).bool_and(raw_start.lower(raw_end));
            let supplied=observed.clone().slice([0..b,0..m,role*2..role*2+1])
                .bool_and(observed.clone().slice([0..b,0..m,role*2+1..role*2+2]));
            fields.push(both_none.bool_or(span).bool_and(supplied.bool_not()).bool_and(real.clone()).float());
        }
        let start=choice(9);let end=choice(10);
        let raw_start=cover(start.clone()).slice([0..b,0..m,0..1]);
        let raw_end=cover(end.clone()).slice([0..b,0..m,1..2]);
        let evidence=start.clone().lower_equal(end.clone()).bool_and(raw_start.lower(raw_end))
            .bool_and(start.clone().not_equal_elem(self.none as i64)).bool_and(end.clone().not_equal_elem(self.none as i64))
            .bool_and(outside.clone().gather(2,start).bool_not()).bool_and(outside.gather(2,end).bool_not())
            .bool_and(real);
        fields.push(evidence.float());
        let fields=Tensor::cat(fields,2);
        if choices.device().is_autodiff() {fields.autodiff()}else{fields}
    }

    pub(crate) fn legal(&self, row: usize, slot: usize, endpoint: PointerEndpoint) -> bool {
        if endpoint.token == self.none { return endpoint.byte_offset == 0; }
        let Some(token) = self.token_offsets.get(row).and_then(|tokens| tokens.get(endpoint.token)).and_then(Option::as_ref) else { return false; };
        self.slot_documents.get(row).and_then(|slots| slots.get(slot)).copied().flatten() == Some(token.document)
            && token.valid_offsets.binary_search(&endpoint.byte_offset).is_ok()
    }
}

#[derive(Module, Debug)]
pub struct PointerHead {
    pub subject_start_query: Linear,
    pub subject_end_query: Linear,
    pub object_start_query: Linear,
    pub object_end_query: Linear,
    pub subject_start_byte_query: Linear,
    pub subject_end_byte_query: Linear,
    pub object_start_byte_query: Linear,
    pub object_end_byte_query: Linear,
    pub masks: Param<Tensor<2>>,
    pub none: Param<Tensor<1>>,
}
/// Shared conditional-byte computation for relation and query-independent mention heads.
pub(crate) fn conditional_byte_logits_selected(query:Tensor<2>,context:&SourcePointerContext,source:Tensor<1,Int>)->Tensor<2> {
    let h=query.dims()[1];
    let positions=context.values.dims()[0]*(context.none+1);
    debug_assert_eq!(query.dims()[0],source.dims()[0]);
    debug_assert_eq!(context.values.dims()[2],h);
    debug_assert_eq!(context.byte_outside.dims(),[context.values.dims()[0],context.none+1,context.byte_classes]);
    debug_assert_eq!(context.offset_features.dims(),[context.byte_classes,h]);
    let values=context.values.clone().reshape([positions,h]).select(0,source.clone());
    let outside=context.byte_outside.clone().reshape([positions,context.byte_classes]).select(0,source);
    ((query+values).matmul(context.offset_features.clone().transpose())/(h as f64).sqrt())
        .mask_fill(outside,f32::NEG_INFINITY)
}

impl PointerHead {
    pub fn new(hidden: usize, device: &Device) -> Self {
        let square = || LinearConfig::new(hidden, hidden).with_bias(false).init(device);
        let embedding = Initializer::Normal {mean: 0.0, std: 0.02};
        Self {
            subject_start_query: square(), subject_end_query: square(),
            object_start_query: square(), object_end_query: square(),
            subject_start_byte_query: square(), subject_end_byte_query: square(),
            object_start_byte_query: square(), object_end_byte_query: square(),
            masks: embedding.init([POINTER_FIELDS, hidden], device), none: embedding.init([hidden], device),
        }
    }

    /// Real queries mask outside tokens with `-inf`; padded queries return zero token and byte logits.
    pub fn logits(&self, hidden: Tensor<3>, context: &SourcePointerContext, range: std::ops::Range<usize>) -> PointerLogits {
        let [b, m, h] = hidden.dims();
        debug_assert!(range.start <= range.end && range.end-range.start == m && range.end <= context.prior.dims()[1]);
        debug_assert_eq!(context.values.dims(),[b,context.none+1,h]);
        debug_assert_eq!(context.outside.dims(),[b,context.prior.dims()[1],context.none+1]);
        let profile = dre_core::profile::exp004("pointer_heads", &hidden)
            .map(|profile| profile.dimensions(context.none, m, 0));
        let token_profile = dre_core::profile::exp004("pointer_token_heads", &hidden)
            .map(|profile| profile.dimensions(context.none, m, 0));
        let outside = context.outside.clone().slice([0..b, range.clone()]);
        let query_missing=context.query_missing.clone().slice([0..b,range]);
        let hidden=hidden.mask_fill(query_missing.clone(),0.0);
        let keys = context.values.clone().swap_dims(1, 2);
        let score = |head: &Linear, query: Tensor<3>| (head.forward(query).matmul(keys.clone()) / (h as f64).sqrt())
            .mask_fill(outside.clone(), f32::NEG_INFINITY);
        let subject_start = score(&self.subject_start_query, hidden.clone());
        let subject_start_embedding = softmax(subject_start.clone(), 2).mask_fill(query_missing.clone(),0.0).matmul(context.values.clone());
        let subject_end = score(&self.subject_end_query, hidden.clone() + subject_start_embedding);
        let object_start = score(&self.object_start_query, hidden.clone());
        let object_start_embedding = softmax(object_start.clone(), 2).mask_fill(query_missing.clone(),0.0).matmul(context.values.clone());
        let object_end = score(&self.object_end_query, hidden.clone() + object_start_embedding);
        let token = [subject_start, subject_end, object_start, object_end];
        if let Some(profile) = token_profile { profile.finish_many(token.iter()); }
        let byte_profile = dre_core::profile::exp004("pointer_byte_heads", &hidden)
            .map(|profile| profile.dimensions(context.none, m, 0));
        let byte_queries = [
            self.subject_start_byte_query.forward(hidden.clone()), self.subject_end_byte_query.forward(hidden.clone()),
            self.object_start_byte_query.forward(hidden.clone()), self.object_end_byte_query.forward(hidden),
        ].map(|query|query.mask_fill(query_missing.clone(),0.0));
        let byte=std::array::from_fn(|field| {
            let indices=token[field].clone().argmax(2).reshape([b,m])
                .mask_fill(query_missing.clone().reshape([b,m]),context.none as i64);
            self.byte_logits(byte_queries[field].clone(),context,indices).mask_fill(query_missing.clone(),0.0)
        });
        let token=token.map(|logits|logits.mask_fill(query_missing.clone(),0.0));
        if let Some(profile) = byte_profile { profile.finish_many(byte.iter()); }
        if let Some(profile) = profile { profile.finish_many(token.iter().chain(byte.iter()).chain(byte_queries.iter())); }
        PointerLogits {token, byte, byte_queries}
    }

    /// Uses the source token's legal byte offsets without allocating a full token-by-byte grid.
    /// Computes only selected-token local offsets, `[B,M,L]`; never all-token local-byte scores.
    pub fn byte_logits(&self, query: Tensor<3>, context: &SourcePointerContext, token_indices: Tensor<2, Int>) -> Tensor<3> {
        let [b, m, h] = query.dims();
        debug_assert_eq!(token_indices.dims(),[b,m]);
        debug_assert_eq!(context.values.dims(),[b,context.none+1,h]);
        debug_assert_eq!(context.row_offsets.dims(),[b,1]);
        let source = (token_indices + context.row_offsets.clone()).reshape([b * m]);
        self.byte_logits_selected(query.reshape([b*m,h]),context,source).reshape([b,m,context.byte_classes])
    }

    /// Conditional byte logits for a compact global list of selected source positions.
    pub fn byte_logits_selected(&self,query:Tensor<2>,context:&SourcePointerContext,source:Tensor<1,Int>)->Tensor<2> {
        conditional_byte_logits_selected(query,context,source)
    }

    pub fn fields(&self, state: &PointerState, context: &SourcePointerContext) -> (Tensor<3>, Tensor<3>) {
        self.fields_impl(state,context,None)
    }

    pub fn fields_retained(&self,state:&PointerState,context:&SourcePointerContext,retained:&crate::remask::RetainedAnswer,
        masked:&Tensor<3>,markers:&Tensor<2>)->(Tensor<3>,Tensor<3>) {
        self.fields_impl(state,context,Some((retained,masked,markers)))
    }

    fn fields_impl(&self,state:&PointerState,context:&SourcePointerContext,
        retained:Option<(&crate::remask::RetainedAnswer,&Tensor<3>,&Tensor<2>)>)->(Tensor<3>,Tensor<3>) {
        if let Some([subject,object])=&state.fixed_fields {
            return (subject.clone(),object.clone());
        }
        let [b, m, h] = [state.visibility.dims()[0], state.visibility.dims()[1], context.values.dims()[2]];
        let fields: [Tensor<3>; POINTER_FIELDS] = std::array::from_fn(|field| {
            let mut rho=state.visibility.clone().slice([0..b,0..m,field..field+1]).mask_fill(context.query_missing.clone(),0.0);
            let inactive_expected=context.query_missing.clone().bool_or(rho.clone().equal_elem(0.0));
            let observed=state.observed.clone().slice([0..b,0..m,field..field+1]).greater_elem(0.5)
                .bool_and(inactive_expected.clone().bool_not());
            let offsets=state.observed_offsets.clone().slice([0..b,0..m,field..field+1])
                .mask_fill(observed.clone().bool_not(),0).reshape([b*m]);
            let byte=context.offset_features.clone().select(0,offsets).reshape([b,m,h])
                .mask_fill(observed.clone().bool_not(),0.0);
            let tokens=state.token[field].clone().mask_fill(context.outside.clone(),0.0);
            let point_indices=tokens.clone().mask_fill(observed.clone().bool_not(),0.0)
                .argmax(2).reshape([b,m])+context.row_offsets.clone();
            let point=context.values.clone().reshape([b*(context.none+1),h])
                .select(0,point_indices.reshape([b*m])).reshape([b,m,h])
                .mask_fill(observed.clone().bool_not(),0.0);
            let soft_inactive=inactive_expected.clone().bool_or(observed.clone());
            let distribution=tokens.mask_fill(soft_inactive.clone(),0.0);
            let soft=distribution.matmul(context.values.clone()).mask_fill(soft_inactive,0.0);
            let mut expected=(soft+point+byte).mask_fill(inactive_expected,0.0);
            if let Some((retained,masked,markers))=retained {
                let role=field/2+1;
                let shown=retained.filled.clone().slice([0..b,0..m,role..role+1])
                    .bool_and(masked.clone().slice([0..b,0..m,field+1..field+2]).lower_elem(0.5))
                    .bool_and(observed.bool_not()).bool_and(context.query_missing.clone().bool_not());
                let factor=field*2+1;
                let tokens=retained.value.clone().slice([0..b,0..m,factor..factor+1])
                    .mask_fill(shown.clone().bool_not(),0).reshape([b,m])+context.row_offsets.clone();
                let offsets=retained.value.clone().slice([0..b,0..m,factor+1..factor+2])
                    .mask_fill(shown.clone().bool_not(),0).reshape([b*m]);
                let value=context.values.clone().reshape([b*(context.none+1),h]).select(0,tokens.reshape([b*m])).reshape([b,m,h])
                    +context.offset_features.clone().select(0,offsets).reshape([b,m,h])
                    +markers.clone().slice([role..role+1]).reshape([1,1,h]);
                expected=expected.mask_where(shown.clone().expand([b,m,h]),value);
                rho=rho.mask_fill(shown,1.0);
            }
            let mask=self.masks.val().slice([field..field+1]).reshape([1,1,h]).expand([b,m,h])
                .mask_fill(context.query_missing.clone().bool_or(rho.clone().equal_elem(1.0)),0.0);
            ((rho.clone().neg().add_scalar(1.0))*mask+rho*expected).mask_fill(context.query_missing.clone(),0.0)
        });
        ((fields[SUBJECT_START].clone() + fields[SUBJECT_END].clone()) * 0.5,
            (fields[OBJECT_START].clone() + fields[OBJECT_END].clone()) * 0.5)
    }

    /// Mean alternative CE over token and exact gold-token-conditioned local byte labels.
    pub fn loss_fields(&self, logits: &PointerLogits, state: &PointerState, context: &SourcePointerContext, targets: &PointerTargets) -> [PointerFieldLoss; POINTER_FIELDS] {
        let [b, m, _] = state.visibility.dims();
        let h = context.values.dims()[2];
        let profile = dre_core::profile::exp004("pointer_boundary_loss", &logits.token[0])
            .map(|profile| profile.dimensions(context.none, m, 0));
        let fields = std::array::from_fn(|field| {
            let target = &targets.fields[field];
            debug_assert_eq!(target.owners.dims(),[target.count]);
            debug_assert_eq!(target.token_indices.dims(),[target.count]);
            debug_assert_eq!(target.source_indices.dims(),[target.count]);
            debug_assert_eq!(target.byte_indices.dims(),[target.count,1]);
            let active=targets.weights.clone().slice([0..b,0..m,field..field+1])
                .mask_fill(context.query_missing.clone(),0.0)
                .mask_fill(state.observed.clone().slice([0..b,0..m,field..field+1]).greater_elem(0.5),0.0);
            let mass = active.clone().sum();
            if target.count == 0 { return PointerFieldLoss {numerator: Tensor::zeros([1], &context.values.device()), mass}; }
            let inactive=active.clone().equal_elem(0.0);
            let token=log_softmax(logits.token[field].clone().mask_fill(inactive,0.0),2)
                .reshape([b*m*(context.none+1)]).select(0,target.token_indices.clone());
            let weight=active.reshape([b*m]).select(0,target.owners.clone())*target.inverse_counts.clone();
            let ignored=weight.clone().equal_elem(0.0);
            let query=logits.byte_queries[field].clone().reshape([b*m,h]).select(0,target.owners.clone())
                .mask_fill(ignored.clone().unsqueeze_dim::<2>(1),0.0);
            let values=context.values.clone().reshape([b*(context.none+1),h]).select(0,target.source_indices.clone())
                .mask_fill(ignored.clone().unsqueeze_dim::<2>(1),0.0);
            let outside=context.byte_outside.clone().reshape([b*(context.none+1),context.byte_classes]).select(0,target.source_indices.clone());
            let bytes=((query+values).matmul(context.offset_features.clone().transpose())/(h as f64).sqrt())
                .mask_fill(outside,f32::NEG_INFINITY).mask_fill(ignored.clone().unsqueeze_dim::<2>(1),0.0);
            let bytes=log_softmax(bytes,1).gather(1,target.byte_indices.clone()).reshape([target.count]);
            PointerFieldLoss {numerator:((token+bytes).mask_fill(ignored,0.0)*weight).sum().neg(),mass}
        });
        if let Some(profile) = profile {
            profile.finish_many(fields.iter().flat_map(|field| [&field.numerator, &field.mass]));
        }
        fields
    }
}



#[derive(Debug, Clone)]
pub struct PointerLogits {
    pub token: [Tensor<3>; POINTER_FIELDS],
    pub byte: [Tensor<3>; POINTER_FIELDS],
    pub byte_queries: [Tensor<3>; POINTER_FIELDS],
}
impl PointerLogits {
    /// Detaches all output handles without copying their source or annotation storage.
    pub fn without_autodiff(&self) -> Self {
        Self {
            token: std::array::from_fn(|field| self.token[field].clone().inner()),
            byte: std::array::from_fn(|field| self.byte[field].clone().inner()),
            byte_queries: std::array::from_fn(|field| self.byte_queries[field].clone().inner()),
        }
    }

    pub fn slot_view(&self, row: usize, range: std::ops::Range<usize>) -> Self {
        Self {
            token: std::array::from_fn(|field| self.token[field].clone().slice([row..row + 1, range.clone()])),
            byte: std::array::from_fn(|field| self.byte[field].clone().slice([row..row + 1, range.clone()])),
            byte_queries: std::array::from_fn(|field| self.byte_queries[field].clone().slice([row..row + 1, range.clone()])),
        }
    }

    pub fn empty(batch: usize, slots: usize, context: &SourcePointerContext) -> Self {
        let device = context.values.device();
        let hidden = context.values.dims()[2];
        Self {
            token: std::array::from_fn(|_| Tensor::zeros([batch, slots, context.none + 1], &device)),
            byte: std::array::from_fn(|_| Tensor::zeros([batch, slots, context.byte_classes], &device)),
            byte_queries: std::array::from_fn(|_| Tensor::zeros([batch, slots, hidden], &device)),
        }
    }
    pub fn cat(chunks: Vec<Self>) -> Self {
        Self {
            token: std::array::from_fn(|field| Tensor::cat(chunks.iter().map(|chunk| chunk.token[field].clone()).collect(), 1)),
            byte: std::array::from_fn(|field| Tensor::cat(chunks.iter().map(|chunk| chunk.byte[field].clone()).collect(), 1)),
            byte_queries: std::array::from_fn(|field| Tensor::cat(chunks.iter().map(|chunk| chunk.byte_queries[field].clone()).collect(), 1)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PointerState {
    pub token: [Tensor<3>; POINTER_FIELDS],
    pub visibility: Tensor<3>,
    pub observed: Tensor<3>,
    pub observed_offsets: Tensor<3, Int>,
    /// Source-derived inputs for a fully supplied chain, not recurrent state.
    /// Their differentiable graph survives soft-state truncation between calls.
    pub(crate) fixed_fields: Option<[Tensor<3>; 2]>,
}
impl PointerState {
    pub fn masked(context: &SourcePointerContext) -> Self {
        let [b, m, _] = context.prior.dims();
        let device = context.values.device();
        Self {token: std::array::from_fn(|_| context.prior.clone()), visibility: Tensor::zeros([b, m, POINTER_FIELDS], &device),
            observed: Tensor::zeros([b, m, POINTER_FIELDS], &device), observed_offsets: int(vec![0; b * m * POINTER_FIELDS], [b, m, POINTER_FIELDS], &device),
            fixed_fields: None}
    }
    pub fn initial(context: &SourcePointerContext, observed: &[[Option<PointerEndpoint>; POINTER_FIELDS]]) -> Result<Self, String> {
        let [b, m, width] = context.prior.dims();
        debug_assert_eq!(width,context.none+1);
        if observed.len() != b * m {return Err("observed pointer count does not match query slots".into());}
        let device = context.values.device();
        let mut flags = vec![0.0; b * m * POINTER_FIELDS];
        let mut offsets = vec![0; b * m * POINTER_FIELDS];
        let mut values: [Vec<f32>; POINTER_FIELDS] = std::array::from_fn(|_| vec![0.0; b * m * width]);
        for (flat, fields) in observed.iter().enumerate() {
            for (field, endpoint) in fields.iter().enumerate() {
                if let Some(endpoint) = endpoint {
                    if !context.legal(flat / m, flat % m, *endpoint) {return Err("observed pointer is outside its document or UTF-8 byte positions".into());}
                    flags[flat * POINTER_FIELDS + field] = 1.0;
                    offsets[flat * POINTER_FIELDS + field] = endpoint.byte_offset as i32;
                    values[field][flat * width + endpoint.token] = 1.0;
                }
            }
        }
        debug_assert_index_bounds(&offsets,context.byte_classes,"pointer observed byte-feature select");
        let all_observed = b * m > 0 && observed.iter().enumerate().all(|(flat,fields)|
            context.slot_documents[flat/m][flat%m].is_none() || fields.iter().all(Option::is_some));
        let fixed_fields = all_observed.then(|| {
            let fields: [Tensor<3>; POINTER_FIELDS] = std::array::from_fn(|field| {
                let tokens: Vec<_> = observed.iter().enumerate().map(|(flat,fields)|
                    (flat/m*width + fields[field].map_or(0,|endpoint|endpoint.token)) as i32).collect();
                let offsets: Vec<_> = observed.iter().map(|fields|
                    fields[field].map_or(0,|endpoint|endpoint.byte_offset) as i32).collect();
                let point = context.values.clone().reshape([b*width,context.values.dims()[2]])
                    .select(0,int(tokens,[b*m],&device)).reshape([b,m,context.values.dims()[2]]);
                let byte = context.offset_features.clone().select(0,int(offsets,[b*m],&device))
                    .reshape([b,m,context.values.dims()[2]]);
                (point+byte).mask_fill(context.query_missing.clone(),0.0)
            });
            [(fields[SUBJECT_START].clone()+fields[SUBJECT_END].clone())*0.5,
                (fields[OBJECT_START].clone()+fields[OBJECT_END].clone())*0.5]
        });
        let observed = float(flags, [b, m, POINTER_FIELDS], &device);
        let token = std::array::from_fn(|field| {
            let mask=observed.clone().slice([0..b,0..m,field..field+1]).greater_elem(0.5);
            context.prior.clone().mask_where(mask.expand([b,m,width]),
                float(std::mem::take(&mut values[field]),[b,m,width],&device))
        });
        Ok(Self {token, visibility: observed.clone(), observed, observed_offsets: int(offsets, [b, m, POINTER_FIELDS], &device),
            fixed_fields})
    }
    /// Derived only from the host observations supplied to `initial`, never a tensor reduction.
    pub(crate) fn all_endpoints_observed(&self)->bool {self.fixed_fields.is_some()}
    /// Supplied endpoint tokens are immutable circuit evidence; padded rows carry no evidence.
    pub fn circuit_evidence(&self, valid: &Tensor<2>) -> CircuitEvidence {
        let [b, m, _] = self.observed.dims();
        assert_eq!(valid.dims(), [b, m]);
        if b * m == 0 { return CircuitEvidence::empty(b, m, &valid.device()); }
        let real = valid.to_data().try_to_vec_as::<f32>().expect("query validity values");
        let observed = self.observed.to_data().try_to_vec_as::<f32>().expect("supplied endpoint flags");
        let invalid = valid.clone().lower_elem(0.5).unsqueeze_dim(2);
        let tokens = Tensor::cat(self.token.iter().map(|token|
            token.clone().mask_fill(invalid.clone(), 0.0).argmax(2)).collect(), 2)
            .to_data().try_to_vec_as::<i64>().expect("supplied endpoint token choices");
        let mut values = vec![0; b * m * CIRCUIT_FIELDS];
        let mut known = vec![false; values.len()];
        for query in 0..b * m {
            if real[query] <= 0.5 { continue; }
            for field in 0..POINTER_FIELDS {
                if observed[query * POINTER_FIELDS + field] > 0.5 {
                    values[query * CIRCUIT_FIELDS + field + 1] = tokens[query * POINTER_FIELDS + field];
                    known[query * CIRCUIT_FIELDS + field + 1] = true;
                }
            }
        }
        CircuitEvidence::from_host(values, known, b, m, &valid.device())
    }
    pub fn update(&self, logits: &PointerLogits, schedule: &DenoiseSchedule) -> Self {
        let [b, m, _] = self.visibility.dims();
        let transitions: [(Tensor<3>, Tensor<3>); POINTER_FIELDS] = std::array::from_fn(|field| {
            let observed = self.observed.clone().slice([0..b, 0..m, field..field + 1]);
            let rho = self.visibility.clone().slice([0..b, 0..m, field..field + 1]);
            let clean=logits.token[field].clone().mask_fill(observed.clone().greater_elem(0.5),0.0);
            let (next, visibility) = crate::diffusion_scheduler::normal_field(&self.token[field], &clean, &rho, schedule);
            let observed = observed.greater_elem(0.5);
            (next.mask_where(observed.clone().expand(self.token[field].dims()), self.token[field].clone()), visibility.mask_fill(observed, 1.0))
        });
        Self {token: std::array::from_fn(|field| transitions[field].0.clone()), visibility: Tensor::cat(transitions.iter().map(|transition| transition.1.clone()).collect(), 2),
            observed: self.observed.clone(), observed_offsets: self.observed_offsets.clone(), fixed_fields:self.fixed_fields.clone()}
    }
    pub fn slot_view(&self, row: usize, range: std::ops::Range<usize>) -> Self {
        Self {token: std::array::from_fn(|field| self.token[field].clone().slice([row..row + 1, range.clone()])),
            visibility: self.visibility.clone().slice([row..row + 1, range.clone()]),
            observed: self.observed.clone().slice([row..row + 1, range.clone()]),
            observed_offsets: self.observed_offsets.clone().slice([row..row + 1, range.clone()]),
            fixed_fields:self.fixed_fields.as_ref().map(|fields|fields.each_ref().map(|field|
                field.clone().slice([row..row+1,range.clone()])))}
    }
    pub fn cat_rows(rows:&[Self])->Self {
        assert!(!rows.is_empty());
        Self {token:std::array::from_fn(|field|Tensor::cat(rows.iter().map(|row|row.token[field].clone()).collect(),0)),
            visibility:Tensor::cat(rows.iter().map(|row|row.visibility.clone()).collect(),0),
            observed:Tensor::cat(rows.iter().map(|row|row.observed.clone()).collect(),0),
            observed_offsets:Tensor::cat(rows.iter().map(|row|row.observed_offsets.clone()).collect(),0),
            fixed_fields:rows.iter().all(Self::all_endpoints_observed).then(||std::array::from_fn(|field|
                Tensor::cat(rows.iter().map(|row|row.fixed_fields.as_ref().unwrap()[field].clone()).collect(),0)))}
    }
    pub fn without_autodiff(&self) -> Self {
        Self {token: std::array::from_fn(|field| self.token[field].clone().inner()), visibility: self.visibility.clone().inner(),
            observed: self.observed.clone().inner(), observed_offsets: self.observed_offsets.clone().inner(),
            fixed_fields:self.fixed_fields.clone()}
    }
    pub fn with_autodiff(&self) -> Self {
        Self {token: std::array::from_fn(|field| self.token[field].clone().autodiff()), visibility: self.visibility.clone().autodiff(),
            observed: self.observed.clone().autodiff(), observed_offsets: self.observed_offsets.clone().autodiff(),
            fixed_fields:self.fixed_fields.clone()}
    }
}

#[derive(Debug, Clone)]
pub struct PointerStepOutput {
    pub annotations: StepOutput,
    pub pointers: PointerLogits,
    /// Actual final post-global-read, normalized query hidden, retained without recomputation.
    pub hidden: Tensor<3>,
}
impl PointerStepOutput {
    pub fn slot_view(&self, row: usize, range: std::ops::Range<usize>) -> Self {
        Self {annotations: self.annotations.slot_view(row, range.clone()),
            pointers: self.pointers.slot_view(row, range.clone()),
            hidden: self.hidden.clone().slice([row..row + 1, range])}
    }
}
#[derive(Debug, Clone)]
pub struct PointerDenoiseOutput {pub annotations: SoftState, pub pointers: PointerState, pub last: Option<PointerStepOutput>, pub steps: usize}

#[derive(Debug, Clone)]
pub struct PointerFieldLoss {pub numerator: Tensor<1>, pub mass: Tensor<1>}
impl PointerFieldLoss {
    pub fn mean(&self) -> Tensor<1> {
        self.numerator.clone() / self.mass.clone().mask_fill(self.mass.clone().equal_elem(0.0), 1.0)
    }
}
#[derive(Debug, Clone)]
pub struct PreparedBoundaryTargets {
    pub owners: Tensor<1, Int>,
    pub token_indices: Tensor<1, Int>,
    pub source_indices: Tensor<1, Int>,
    pub byte_indices: Tensor<2, Int>,
    pub inverse_counts: Tensor<1>,
    pub count: usize,
}
#[derive(Debug, Clone)]
pub struct PointerTargets {
    pub fields: [PreparedBoundaryTargets; POINTER_FIELDS],
    pub weights: Tensor<3>,
}
impl PointerTargets {
    pub fn new(context: &SourcePointerContext, alternatives: &[[Vec<PointerEndpoint>; POINTER_FIELDS]], weights: &[[f32; POINTER_FIELDS]], device: &Device) -> Result<Self, String> {
        let [b, m, width] = context.prior.dims();
        debug_assert_eq!(width,context.none+1);
        if alternatives.len() != b * m || weights.len() != b * m {return Err("pointer targets do not match query slots".into());}
        let mut normalized_weights = vec![0.0; b * m * POINTER_FIELDS];
        let mut prepared = Vec::with_capacity(POINTER_FIELDS);
        for field in 0..POINTER_FIELDS {
            let mut owners = Vec::new(); let mut token_indices = Vec::new(); let mut source_indices = Vec::new();
            let mut byte_indices = Vec::new(); let mut inverse_counts = Vec::new();
            for flat in 0..b * m {
                let weight = weights[flat][field];
                if !weight.is_finite() || weight < 0.0 {return Err("pointer target weight must be finite and nonnegative".into());}
                let choices: std::collections::BTreeSet<_> = alternatives[flat][field].iter().copied().collect();
                if choices.is_empty() || weight == 0.0 {continue;}
                normalized_weights[flat * POINTER_FIELDS + field] = weight;
                let inverse_count = 1.0 / choices.len() as f32;
                for endpoint in choices {
                    if !context.legal(flat / m, flat % m, endpoint) {return Err("pointer target is outside its document or legal UTF-8 offsets".into());}
                    owners.push(flat as i32);
                    token_indices.push((flat * width + endpoint.token) as i32);
                    source_indices.push(((flat / m) * width + endpoint.token) as i32);
                    byte_indices.push(endpoint.byte_offset as i32);
                    inverse_counts.push(inverse_count);
                }
            }
            let count = owners.len();
            debug_assert_index_bounds(&owners,b*m,"pointer target query owners");
            debug_assert_index_bounds(&token_indices,b*m*width,"pointer target flattened token labels");
            debug_assert_index_bounds(&source_indices,b*width,"pointer target source positions including NONE");
            debug_assert_index_bounds(&byte_indices,context.byte_classes,"pointer target local byte labels");
            prepared.push(PreparedBoundaryTargets {owners: int(owners, [count], device), token_indices: int(token_indices, [count], device),
                source_indices: int(source_indices, [count], device), byte_indices: int(byte_indices, [count, 1], device),
                inverse_counts: float(inverse_counts, [count], device), count});
        }
        Ok(Self {fields: prepared.try_into().expect("four prepared boundary fields"), weights: float(normalized_weights, [b, m, POINTER_FIELDS], device)})
    }
}

#[cfg(test)]
mod coherence_tests {
    use super::*;

    /// Two real queries over "Bob Acme" and two padded slots. Choices come from argmax, as in production,
    /// so they carry the backend's own integer dtype alongside the context's index tensors.
    fn coherence_case(device: &Device) {
        let text = "Bob Acme";
        let offsets = [(0, 3), (4, 8)];
        let layout = dre_core::DocumentLayout::one_document_per_row(&[2], 4);
        let plan = SlotPlan::queries(&layout, &[vec![2]]).unwrap().with_slot_padding(4);
        let docs = [SourcePointerDocument { row: 0, document: 0, first_token: 0, text, token_offsets: &offsets }];
        let context = SourcePointerContext::new(&plan, Tensor::zeros([1, 4, 8], device), &docs, Tensor::zeros([8], device)).unwrap();
        let none = context.none;
        // R, subject start/end token+byte, object start/end token+byte, evidence start/end.
        let mut data = vec![
            1, 0, 0, 0, 3, 1, 0, 1, 4, 0, 1, // subject "Bob", object "Acme", evidence tokens 0..=1
            1, 1, 0, 0, 3, none, 0, none, 0, 1, 0, // reversed subject, NONE object, reversed evidence
        ];
        data.extend(std::iter::repeat_n(0, 22));
        let classes = none + 1;
        let scores: Vec<f32> = data.iter().flat_map(|&value| (0..classes).map(move |class| f32::from(u8::from(class == value)))).collect();
        let choices = Tensor::<4>::from_data(TensorData::new(scores, [1, 4, 11, classes]), device).argmax(3).reshape([1, 4, 11]);
        let valid = plan.tensors(device).slot_valid;
        let fields = context.coherent_choices(&choices, &Tensor::zeros([1, 4, 4], device), &valid);
        assert_eq!(fields.to_data().to_vec::<f32>().unwrap(), vec![
            1.0, 1.0, 1.0, 1.0,
            1.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ]);
    }

    #[test]
    fn a5_observed_endpoints_cache_uses_host_flags_and_survives_row_views_cpu() {
        let device=Device::ndarray();
        let layout=dre_core::DocumentLayout::one_document_per_row(&[2],4);
        let plan=SlotPlan::queries(&layout,&[vec![2]]).unwrap().with_slot_padding(4);
        let context=SourcePointerContext::new(&plan,Tensor::from_data(
            [[[0.2f32,-0.3],[0.4,0.7],[0.0,0.0],[0.0,0.0]]],&device),
            &[SourcePointerDocument {row:0,document:0,first_token:0,text:"Bob Acme",token_offsets:&[(0,3),(4,8)]}],
            Tensor::from_data([0.8f32,-0.6],&device)).unwrap();
        let head=PointerHead::new(2,&device);
        let endpoint=|token,byte_offset|Some(PointerEndpoint {token,byte_offset});
        let mut observations=vec![[None;4];4];
        observations[0]=[endpoint(0,0),endpoint(0,3),endpoint(1,0),endpoint(1,4)];
        observations[1]=[endpoint(context.none,0);4];
        let state=PointerState::initial(&context,&observations).unwrap();
        assert!(state.all_endpoints_observed());
        let mut generic=state.clone();generic.fixed_fields=None;
        let expected=head.fields(&generic,&context);
        let actual=head.fields(&state,&context);
        assert_eq!(actual.0.to_data(),expected.0.to_data());
        assert_eq!(actual.1.to_data(),expected.1.to_data());
        let view=state.slot_view(0,0..2);
        let joined=PointerState::cat_rows(&[view.clone(),view]);
        assert!(joined.all_endpoints_observed());
        let restored=joined.slot_view(1,0..2).without_autodiff().with_autodiff();
        let restored=head.fields(&restored,&context.slot_view(0,0..2));
        assert_eq!(restored.0.to_data(),expected.0.slice([0..1,0..2]).to_data());
        assert_eq!(restored.1.to_data(),expected.1.slice([0..1,0..2]).to_data());
        observations[1][3]=None;
        let mut partial=PointerState::initial(&context,&observations).unwrap();
        assert!(!partial.all_endpoints_observed());
        partial.observed=Tensor::ones([1,4,4],&device);
        assert!(!partial.all_endpoints_observed(),"device values do not select the specialized path");
    }

    #[test]
    fn exp004_coherent_choices_accept_complete_argmax_spans_cpu() {
        coherence_case(&Device::ndarray());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_coherent_choices_accept_complete_argmax_spans_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"), "explicit Spark CUDA execution requires DRE_TEST_GPU=1");
        coherence_case(&dre_core::gpu_device());
    }
}
