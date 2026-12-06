//! EXP-004: four full-source token boundaries with exact in-piece UTF-8 byte offsets.
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, softmax};
use crate::plan::{SlotPlan, boolean, float};

pub const SUBJECT_START: usize = 0;
pub const SUBJECT_END: usize = 1;
pub const OBJECT_START: usize = 2;
pub const OBJECT_END: usize = 3;
pub const POINTER_FIELDS: usize = 4;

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

/// Source features and legal local byte positions, prepared once and reused by every refinement step.
/// Token values are `[B,T+1,h]`; the final position is NONE. No source-token square is constructed.
#[derive(Debug, Clone)]
pub struct SourcePointerContext {
    /// Source-only features with physical padding selected to zero before arithmetic.
    pub h_final: Tensor<3>,
    pub values: Tensor<3>,
    pub outside: Tensor<3, Bool>,
    pub(crate) query_missing: Tensor<3,Bool>,
    source_missing: Tensor<3,Bool>,
    pub byte_outside: Tensor<3, Bool>,
    pub offset_features: Tensor<2>,
    pub token_offsets: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<SourceToken>>>>>,
    pub slot_documents: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,
    pub none: usize,
    pub byte_classes: usize,
    pub(crate) document_ranges: std::sync::Arc<Vec<std::sync::Arc<Vec<(usize, usize)>>>>,
    pub(crate) products: std::sync::Arc<crate::document_product::DocumentProducts>,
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
        let (h_final,values)=Self::source_values(h_final,none_embedding,source_missing.clone());
        let (outside, slot_documents, query_missing) = Self::slot_tensors(plan, &device);
        let features = (0..byte_classes).flat_map(|position| position_features(position, h)).collect();
        let document_ranges = std::sync::Arc::new((0..b).map(|row| std::sync::Arc::new(
            (0..plan.documents_in_row(row)).map(|document| plan.document_range(row, document)).collect())).collect());
        let products = Self::products(&slot_documents, &document_ranges, t, &values);
        Ok(Self {
            h_final,
            values,
            outside,
            query_missing,
            source_missing,
            byte_outside: boolean(byte_outside, [b, t + 1, byte_classes], &device),
            offset_features: float(features, [byte_classes, h], &device),
            token_offsets: std::sync::Arc::new(token_offsets.into_iter().map(std::sync::Arc::new).collect()),
            slot_documents, none: t, byte_classes,
            document_ranges, products,
        })
    }

    fn source_values(h_final:Tensor<3>,none_embedding:Tensor<1>,missing:Tensor<3,Bool>)->(Tensor<3>,Tensor<3>){
        let [batch,_,hidden]=h_final.dims();
        let source=h_final.mask_fill(missing,0.0);
        let values=Tensor::cat(vec![source.clone(),none_embedding.reshape([1,1,hidden]).expand([batch,1,hidden])],1);
        (source,values)
    }

    /// Reuse source legality and support data; only this pass's source and NONE
    /// values join its learned graph. No parameter projection is cached here.
    pub fn with_source_values(&self,h_final:Tensor<3>,none_embedding:Tensor<1>)->Result<Self,String>{
        if h_final.dims()!=self.h_final.dims()||none_embedding.dims()!=[self.h_final.dims()[2]]{
            return Err("replacement pointer values must preserve source and hidden axes".into());
        }
        let autodiff=h_final.device().is_autodiff();
        let mut context=self.without_autodiff();
        if autodiff{
            context.offset_features=context.offset_features.autodiff().detach();
        }
        (context.h_final,context.values)=Self::source_values(h_final,none_embedding,context.source_missing.clone());
        Ok(context)
    }

    /// The same source context for another slot set of the same documents (H048 opening and
    /// closing). Source values, legality and byte metadata are reused; only slot rows change.
    pub fn with_plan(&self,plan:&SlotPlan)->Result<Self,String>{
        let [b,t,_]=self.h_final.dims();
        if (b,t)!=(plan.batch(),plan.tokens())||(0..b).any(|row|(0..plan.documents_in_row(row))
            .any(|document|self.document_ranges[row].get(document)!=Some(&plan.document_range(row,document)))) {
            return Err("a slot set must keep the context's documents".into());
        }
        let mut context=self.clone();
        let (outside,slot_documents,query_missing)=Self::slot_tensors(plan,&self.h_final.device());
        context.products=Self::products(&slot_documents,&self.document_ranges,self.none,&self.values);
        (context.outside,context.slot_documents,context.query_missing)=(outside,slot_documents,query_missing);
        Ok(context)
    }

    /// Gather source rows while retaining token and byte coordinates. The new slot plan uses the
    /// selected rows in the same order, with fresh slot ownership and document products.
    pub fn select_source_rows(&self, rows: &[usize], plan: &SlotPlan) -> Result<Self, String> {
        let [batch, tokens, _] = self.h_final.dims();
        if rows.len() != plan.batch() || tokens != plan.tokens()
            || rows.iter().enumerate().any(|(new, &old)| {
                old >= batch || self.document_ranges[old].len() != plan.documents_in_row(new)
                    || self.document_ranges[old].iter().enumerate().any(|(doc, &range)| {
                        plan.try_document_range(new, doc) != Some(range)
                    })
            })
        {
            return Err("selected pointer rows do not match the slot plan".into());
        }
        let device = self.h_final.device();
        let indices = crate::plan::int(rows.iter().map(|&row| row as i32).collect(), [rows.len()], &device);
        let values = self.values.clone().select(0, indices.clone());
        let document_ranges = std::sync::Arc::new(rows.iter()
            .map(|&row| self.document_ranges[row].clone()).collect());
        let (outside, slot_documents, query_missing) = Self::slot_tensors(plan, &device);
        let products = Self::products(&slot_documents, &document_ranges, self.none, &values);
        Ok(Self {
            h_final: self.h_final.clone().select(0, indices.clone()),
            values,
            outside,
            query_missing,
            source_missing: self.source_missing.clone().select(0, indices.clone()),
            byte_outside: self.byte_outside.clone().select(0, indices),
            offset_features: self.offset_features.clone(),
            token_offsets: std::sync::Arc::new(rows.iter().map(|&row| self.token_offsets[row].clone()).collect()),
            slot_documents,
            none: self.none,
            byte_classes: self.byte_classes,
            document_ranges,
            products,
        })
    }

    fn products(
        documents: &std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,
        ranges: &std::sync::Arc<Vec<std::sync::Arc<Vec<(usize, usize)>>>>,
        none: usize, values: &Tensor<3>,
    ) -> std::sync::Arc<crate::document_product::DocumentProducts> {
        std::sync::Arc::new(crate::document_product::DocumentProducts::new(
            documents, ranges, none, &values.clone().inner().device()))
    }

    fn slot_tensors(plan: &SlotPlan, device: &Device) -> (Tensor<3, Bool>,
        std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,Tensor<3,Bool>) {
        let (b, m, t) = (plan.batch(), plan.slots_per_row(), plan.tokens());
        let mut outside = vec![true; b * m * (t + 1)];
        let mut documents = vec![vec![None; m]; b];
        for row in 0..b {
            for slot in 0..m {
                let base = (row * m + slot) * (t + 1);
                if let Some(entry) = plan.slot(row, slot) {
                    documents[row][slot] = Some(entry.document);
                    let (first, last) = plan.document_range(row, entry.document);
                    outside[base + first..=base + last].fill(false);
                }
                outside[base + t] = false;
            }
        }
        let query_missing=boolean(documents.iter().flat_map(|row|row.iter().map(Option::is_none)).collect(),[b,m,1],device);
        (boolean(outside, [b, m, t + 1], device),
            std::sync::Arc::new(documents.into_iter().map(std::sync::Arc::new).collect()),query_missing)
    }

    #[cfg(test)]
    /// Reuses the encoded source and byte metadata for another slot plan over the identical source layout.
    pub(crate) fn for_plan(&self, plan: &SlotPlan) -> Result<Self, String> {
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
        let (outside, slot_documents, query_missing) = Self::slot_tensors(plan, &self.values.device());
        let products = Self::products(&slot_documents, &self.document_ranges, self.none, &self.values);
        Ok(Self {h_final: self.h_final.clone(), values: self.values.clone(), outside,
            query_missing,
            source_missing:self.source_missing.clone(),
            byte_outside: self.byte_outside.clone(), offset_features: self.offset_features.clone(),
            token_offsets: self.token_offsets.clone(), slot_documents, none: self.none, byte_classes: self.byte_classes,
            document_ranges: self.document_ranges.clone(), products})
    }

    pub fn without_autodiff(&self) -> Self {
        let mut context = self.clone();
        context.h_final = self.h_final.clone().inner();
        context.values = self.values.clone().inner();
        context.outside = self.outside.clone().inner();
        context.source_missing = self.source_missing.clone().inner();
        context.query_missing=self.query_missing.clone().inner();
        context.byte_outside = self.byte_outside.clone().inner();
        context.offset_features = self.offset_features.clone().inner();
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

    /// Every legal token/byte alias of an increasing raw source span.
    pub fn span_endpoints(&self, row: usize, document: usize, start: usize, end: usize) -> Vec<[PointerEndpoint; 2]> {
        if start >= end { return Vec::new(); }
        let starts = self.endpoints(row, document, start);
        let ends = self.endpoints(row, document, end);
        let mut representations: Vec<_> = starts.into_iter().flat_map(|start|
            ends.iter().copied().map(move |end| [start, end])).collect();
        representations.sort_unstable();
        representations.dedup();
        representations
    }

    pub fn raw_offset(&self, row: usize, endpoint: PointerEndpoint) -> Option<usize> {
        let token = self.token_offsets.get(row)?.get(endpoint.token)?.as_ref()?;
        token.valid_offsets.binary_search(&endpoint.byte_offset).ok()?;
        Some(token.start + endpoint.byte_offset)
    }

    /// A complete role is coherent only with an increasing source interval.
    /// This does not repair or alter the individually committed endpoint values.
    pub fn coherent_span(&self,row:usize,query:usize,start:PointerEndpoint,end:PointerEndpoint)->Option<(usize,usize)> {
        if start.token==self.none||end.token==self.none||!self.legal(row,query,start)||!self.legal(row,query,end) {return None;}
        let raw=self.raw_offset(row,start).zip(self.raw_offset(row,end))?;
        if raw.0>=raw.1 {return None;}
        let document=self.slot_documents[row][query]?;
        self.token_offsets[row].iter().flatten().any(|token|token.document==document&&token.start<raw.1&&raw.0<token.end)
            .then_some(raw)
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
    /// Start-conditioned end MLPs (2H + 1 -> 2H -> H, AGENTS.md "Faithful first"):
    /// condition subject_end and object_end (both token and byte queries) on the exact revealed
    /// start embedding when revealed, or the expected start embedding when hidden, at O(Q·H²) cost.
    pub subject_end_in: Linear,
    pub subject_end_out: Linear,
    pub object_end_in: Linear,
    pub object_end_out: Linear,
    pub subject_start_byte_query: Linear,
    pub subject_end_byte_query: Linear,
    pub object_start_byte_query: Linear,
    pub object_end_byte_query: Linear,
    /// Source-side byte projection, initially the identity.
    pub byte_source: Linear,
    /// Weight on the offset part of a hidden start embedding, one value per role.
    pub hidden_start_byte_scale: Param<Tensor<1>>,
    pub masks: Param<Tensor<2>>,
    pub none: Param<Tensor<1>>,
}

impl PointerHead {
    pub fn new(hidden: usize, device: &Device) -> Self {
        let square = || LinearConfig::new(hidden, hidden).with_bias(false).init(device);
        let embedding = Initializer::Normal {mean: 0.0, std: 0.02};
        Self {
            subject_start_query: square(), subject_end_query: square(),
            object_start_query: square(), object_end_query: square(),
            subject_end_in: LinearConfig::new(2 * hidden + 1, 2 * hidden).init(device),
            subject_end_out: LinearConfig::new(2 * hidden, hidden).init(device),
            object_end_in: LinearConfig::new(2 * hidden + 1, 2 * hidden).init(device),
            object_end_out: LinearConfig::new(2 * hidden, hidden).init(device),
            subject_start_byte_query: square(), subject_end_byte_query: square(),
            object_start_byte_query: square(), object_end_byte_query: square(),
            byte_source:Linear{weight:Param::from_tensor(Tensor::<2>::eye(hidden,device)),bias:None},
            hidden_start_byte_scale:Initializer::Ones.init([2],device),
            masks: embedding.init([POINTER_FIELDS, hidden], device), none: embedding.init([hidden], device),
        }
    }


    /// Token potentials and conditional-byte queries; token draws choose byte support later.
    /// `start_embeddings`: `[s0, o0]` (`[B, M, H]`) from the current masked state; `start_revealed`:
    /// `[r_s0, r_o0]` (`[B, M, 1]`). `token_priors`: optional `[s0, s1, o0, o1]` SpanPrior token
    /// biases (`[B, T+1]`), applied BEFORE computing `expected_*_start` (H148) so PointerHead and
    /// `span_band` condition on the exact same start distribution.
    pub(crate) fn features(&self, hidden: Tensor<3>, context: &SourcePointerContext,
        products:&crate::document_product::PreparedDocumentSource<'_>, start_embeddings: [Tensor<3>; 2], start_revealed: [Tensor<3>; 2],
        token_priors: Option<&[Tensor<2>; POINTER_FIELDS]>, byte_source:&PreparedPointerSource) -> PointerFeatures {
        let [b, m, h] = hidden.dims();
        debug_assert_eq!(m,context.outside.dims()[1]);
        debug_assert_eq!(context.values.dims(),[b,context.none+1,h]);
        debug_assert_eq!([context.outside.dims()[0],context.outside.dims()[2]],[b,context.none+1]);
        let profile = dre_core::profile::exp004("pointer_heads", &hidden)
            .map(|profile| profile.dimensions(context.none, m, 0));
        let token_profile = dre_core::profile::exp004("pointer_token_heads", &hidden)
            .map(|profile| profile.dimensions(context.none, m, 0));
        let outside=context.outside.clone();
        let query_missing=context.query_missing.clone();
        let hidden=hidden.mask_fill(query_missing.clone(),0.0);
        let score = |head: &Linear, query: Tensor<3>, field: usize| {
            let mut logits = products.scores(head.forward(query)) / (h as f64).sqrt();
            if let Some(priors) = token_priors {
                logits = logits + priors[field].clone().unsqueeze_dim::<3>(1);
            }
            logits.mask_fill(outside.clone(), f32::NEG_INFINITY)
        };
        let expected_start=|logits:Tensor<3>,role:usize|{
            let scale=self.hidden_start_byte_scale.val().slice([role..role+1]).reshape([1,1,1]);
            let values=context.values.clone()+byte_source.expected_offset.clone()*scale;
            context.products.prepare(values).expected(softmax(logits,2).mask_fill(query_missing.clone(),0.0))
        };
        let subject_start = score(&self.subject_start_query, hidden.clone(), SUBJECT_START);
        let expected_subject_start = expected_start(subject_start.clone(),0);
        let effective_subject_start = start_embeddings[0].clone() * start_revealed[0].clone()
            + expected_subject_start * (start_revealed[0].clone().neg() + 1.0);
        let subject_end_hidden = (hidden.clone() + self.subject_end_out.forward(gelu(self.subject_end_in.forward(
            Tensor::cat(vec![hidden.clone(), effective_subject_start, start_revealed[0].clone()], 2))))).mask_fill(query_missing.clone(), 0.0);
        let subject_end = score(&self.subject_end_query, subject_end_hidden.clone(), SUBJECT_END);
        let object_start = score(&self.object_start_query, hidden.clone(), OBJECT_START);
        let expected_object_start = expected_start(object_start.clone(),1);
        let effective_object_start = start_embeddings[1].clone() * start_revealed[1].clone()
            + expected_object_start * (start_revealed[1].clone().neg() + 1.0);
        let object_end_hidden = (hidden.clone() + self.object_end_out.forward(gelu(self.object_end_in.forward(
            Tensor::cat(vec![hidden.clone(), effective_object_start, start_revealed[1].clone()], 2))))).mask_fill(query_missing.clone(), 0.0);
        let object_end = score(&self.object_end_query, object_end_hidden.clone(), OBJECT_END);
        let token = [subject_start, subject_end, object_start, object_end];
        if let Some(profile) = token_profile { profile.finish_many(token.iter()); }
        let byte_queries = [
            self.subject_start_byte_query.forward(hidden.clone()), self.subject_end_byte_query.forward(subject_end_hidden),
            self.object_start_byte_query.forward(hidden), self.object_end_byte_query.forward(object_end_hidden),
        ].map(|query|query.mask_fill(query_missing.clone(),0.0));
        let token=token.map(|logits|logits.mask_fill(query_missing.clone(),0.0));
        if let Some(profile) = profile { profile.finish_many(token.iter().chain(byte_queries.iter())); }
        PointerFeatures {token,byte_queries}
    }
}


#[derive(Debug, Clone)]
pub(crate) struct PointerFeatures {
    pub token: [Tensor<3>; POINTER_FIELDS],
    pub byte_queries: [Tensor<3>; POINTER_FIELDS],
}

/// Byte conditionals inside an endpoint token: per-field queries `[4,B·Q,C]` and the
/// source term `[B,T+1,C]` over the offset features.
#[derive(Debug, Clone)]
pub struct ByteProjection {
    pub query: Tensor<3>,
    pub source: Tensor<3>,
}

#[derive(Debug, Clone)]
pub(crate) struct PreparedPointerSource {
    pub byte_logits:Tensor<3>,
    expected_offset:Tensor<3>,
}

impl ByteProjection {
    pub(crate) fn prepare_source(pointer:&PointerHead,context:&SourcePointerContext)->PreparedPointerSource {
        let [rows,width,hidden]=context.values.dims();
        let offsets=context.offset_features.clone();
        // Apply the source map on the shared offset basis to avoid a hidden-by-hidden product
        // for every source token. The conditioned circuit still uses the per-field query below.
        let keys=offsets.clone().matmul(pointer.byte_source.weight.val().transpose()).transpose();
        let byte_logits=(context.values.clone().reshape([rows*width,hidden]).matmul(keys)/(hidden as f64).sqrt())
            .reshape([rows,width,context.byte_classes]);
        let outside=context.byte_outside.clone();
        let probabilities=softmax(byte_logits.clone().mask_fill(outside.clone(),f32::NEG_INFINITY)
            .mask_fill(outside.clone().all_dim(2),0.0),2).mask_fill(outside,0.0);
        // Positive NONE retains its own token embedding and has no hidden offset adjustment.
        let positions=Tensor::<1,Int>::arange(0..width as i64,&context.values.device());
        let none=positions.equal_elem(context.none as i64).reshape([1,width,1]);
        let expected_offset=probabilities.matmul(offsets.unsqueeze_dim::<3>(0)).mask_fill(none,0.0);
        PreparedPointerSource{byte_logits,expected_offset}
    }

    pub(crate) fn new(byte_queries: &[Tensor<3>; POINTER_FIELDS], context: &SourcePointerContext,
        source:&PreparedPointerSource) -> Self {
        let hidden=context.values.dims()[2];
        let owners = byte_queries[0].dims()[0] * byte_queries[0].dims()[1];
        let classes = context.byte_classes;
        let offsets = context.offset_features.clone().transpose();
        let scale = (hidden as f64).sqrt();
        Self {
            query: Tensor::cat(byte_queries.iter().map(|query| query.clone().reshape([owners, hidden])
                .matmul(offsets.clone()) / scale).collect(), 0).reshape([POINTER_FIELDS, owners, classes]),
            source:source.byte_logits.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h160_head_byte_source_identity_and_valid_offset_expectation_cpu() {
        let device=Device::ndarray();
        let layout=dre_core::DocumentLayout::one_document_per_row(&[1],2);
        let plan=SlotPlan::queries(&layout,&[vec![1]]).unwrap();
        let context=SourcePointerContext::new(&plan,float(vec![1.0,0.3,4.0,5.0],[1,2,2],&device),
            &[SourcePointerDocument{row:0,document:0,first_token:0,text:"é",token_offsets:&[(0,2)]}],
            float(vec![0.4,0.6],[2],&device)).unwrap();
        let pointer=PointerHead::new(2,&device);
        let prepared=ByteProjection::prepare_source(&pointer,&context);
        let legacy=(context.values.clone().reshape([3,2]).matmul(context.offset_features.clone().transpose())
            /2.0_f64.sqrt()).reshape([1,3,3]);
        let values=|tensor:&Tensor<3>|tensor.to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(values(&prepared.byte_logits),values(&legacy));

        let offsets=[0,2].map(|i|position_features(i,2).map(f64::from).collect::<Vec<_>>());
        let masses=offsets.each_ref().map(|offset|((offset[0]+0.3*offset[1])/2.0_f64.sqrt()).exp());
        let expected=(0..2).map(|feature|(masses[0]*offsets[0][feature]+masses[1]*offsets[1][feature])
            /(masses[0]+masses[1])).collect::<Vec<_>>();
        let actual=values(&prepared.expected_offset);
        for (&value,reference) in actual[..2].iter().zip(expected) {
            assert!((f64::from(value)-reference).abs()<2e-6);
        }
        assert_eq!(actual[2..],[0.0;4]);
    }

    #[test]
    fn h160_head_hidden_start_offsets_use_the_warm_start_scale_and_reveal_flag_cpu() {
        let device=Device::ndarray();
        let layout=dre_core::DocumentLayout::one_document_per_row(&[1],1);
        let plan=SlotPlan::queries(&layout,&[vec![1]]).unwrap();
        let context=SourcePointerContext::new(&plan,float(vec![1.0,0.3],[1,1,2],&device),
            &[SourcePointerDocument{row:0,document:0,first_token:0,text:"é",token_offsets:&[(0,2)]}],
            Tensor::zeros([2],&device)).unwrap();
        let mut pointer=PointerHead::new(2,&device);
        let linear=|weights,bias|Linear{weight:Param::from_tensor(weights),bias:Some(Param::from_tensor(bias))};
        let select=|rows,cols,row|{
            Tensor::<2>::zeros([rows,cols],&device).slice_assign([row..row+1,0..1],Tensor::ones([1,1],&device))
        };
        pointer.subject_end_in=linear(select(5,4,2),Tensor::zeros([4],&device));
        pointer.subject_end_out=linear(select(4,2,0),Tensor::zeros([2],&device));
        pointer.subject_end_query.weight=Param::from_tensor(Tensor::<2>::eye(2,&device));
        let prepared=ByteProjection::prepare_source(&pointer,&context);
        let products=context.products.prepare(context.values.clone());
        let features=|pointer:&PointerHead,revealed|pointer.features(Tensor::zeros([1,1,2],&device),
            &context,&products,std::array::from_fn(|_|Tensor::ones([1,1,2],&device)),
            std::array::from_fn(|_|Tensor::ones([1,1,1],&device)*revealed),None,&prepared)
            .token[SUBJECT_END].to_data().try_to_vec_as::<f32>().unwrap();
        let fresh_hidden=features(&pointer,0.0);
        let fresh_visible=features(&pointer,1.0);
        pointer.hidden_start_byte_scale=Initializer::Zeros.init([2],&device);
        let lifted=features(&pointer,0.0);
        let explicit=gelu(Tensor::<1>::from_floats([0.5],&device)).to_data().try_to_vec_as::<f32>().unwrap()[0]/2.0_f32.sqrt();
        assert!((lifted[0]-explicit).abs()<1e-6);
        assert!(fresh_hidden[0]>lifted[0]);
        assert_eq!(features(&pointer,1.0),fresh_visible);
    }

    #[test]
    fn triplet_source_spans_preserve_exact_utf8_and_documents_cpu() {
        let device=Device::ndarray();
        let layout=dre_core::DocumentLayout::packed(vec![vec![2,1]],3);
        let plan=SlotPlan::queries(&layout,&[vec![2,1]]).unwrap().with_slot_padding(4);
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,3,4],&device),
            &[SourcePointerDocument{row:0,document:0,first_token:0,text:"é Bob",token_offsets:&[(0,2),(3,6)]},
              SourcePointerDocument{row:0,document:1,first_token:2,text:"乙",token_offsets:&[(0,3)]}],
            Tensor::zeros([4],&device)).unwrap();
        let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
        assert_eq!(context.coherent_span(0,0,point(0,0),point(0,2)),Some((0,2)));
        assert_eq!(context.coherent_span(0,0,point(0,1),point(0,2)),None);
        assert_eq!(context.coherent_span(0,0,point(0,0),point(2,3)),None);
        assert_eq!(context.coherent_span(0,3,point(0,0),point(0,2)),None);
        assert_eq!(context.coherent_span(0,2,point(2,0),point(2,3)),Some((0,3)));
    }

    #[test]
    fn overlapping_source_covers_keep_every_span_alias_cpu() {
        let device=Device::ndarray();
        let plan=SlotPlan::queries(&dre_core::DocumentLayout::one_document_per_row(&[2],2),&[vec![1]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
            &[SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(0,2)]}],
            Tensor::zeros([2],&device)).unwrap();
        let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
        let aliases=context.span_endpoints(0,0,0,2);
        assert_eq!(aliases,vec![[point(0,0),point(0,2)],[point(0,0),point(1,2)],[point(1,0),point(0,2)],[point(1,0),point(1,2)]]);
        for start in 0..2 {for end in 0..2 {
            assert_eq!(context.coherent_span(0,0,point(start,0),point(end,2)).is_some(),
                aliases.contains(&[point(start,0),point(end,2)]));
        }}
        assert_eq!(context.raw_offset(0,point(1,0)),Some(0));
        assert_eq!(context.raw_offset(0,point(0,2)),Some(2));
        assert_eq!(context.coherent_span(0,0,point(1,0),point(0,2)),Some((0,2)));
    }
    #[test]
    fn monotone_nonoverlapping_covers_preserve_raw_order_proposal_support_cpu() {
        let device=Device::ndarray();
        for covers in [vec![(0,1),(1,2)],vec![(0,0),(0,1),(1,1),(1,2)],vec![(0,1),(3,4)]] {
            assert!(covers.windows(2).all(|pair|pair[0].0<=pair[1].0&&pair[0].1<=pair[1].1&&pair[0].1<=pair[1].0),
                "address-support equality requires monotone AND non-overlapping covers");
            let count=covers.len();
            let plan=SlotPlan::queries(&dre_core::DocumentLayout::one_document_per_row(&[count],count),&[vec![1]]).unwrap();
            let context=SourcePointerContext::new(&plan,Tensor::zeros([1,count,2],&device),
                &[SourcePointerDocument{row:0,document:0,first_token:0,text:"abcd",token_offsets:&covers}],
                Tensor::zeros([2],&device)).unwrap();
            for a in 0..=count {for b in 0..=count {for x in 0..=4 {for y in 0..=4 {
                let start=PointerEndpoint{token:a,byte_offset:x};let end=PointerEndpoint{token:b,byte_offset:y};
                // Independent oracle: legal endpoints, raw order and source overlap.
                let old=context.raw_offset(0,start).zip(context.raw_offset(0,end)).filter(|&(s,e)|
                    a!=context.none&&b!=context.none&&context.legal(0,0,start)&&context.legal(0,0,end)&&s<e
                    &&covers.iter().any(|&(first,last)|first<e&&s<last));
                assert_eq!(context.coherent_span(0,0,start,end),old,"covers={covers:?}, {start:?}..{end:?}");
            }}}}
        }
    }
    #[test]
    fn overlapping_and_nested_covers_preserve_every_legal_span_alias_cpu() {
        let device=Device::ndarray();
        for (text,covers) in [("ab",vec![(0,2),(0,2)]),
            ("éab",vec![(0,3),(2,4)]),("éab",vec![(0,0),(0,3),(2,3),(2,4)]),
            ("éab",vec![(0,4),(2,3),(2,2)])] {
            let count=covers.len();
            let plan=SlotPlan::queries(&dre_core::DocumentLayout::one_document_per_row(&[count],count),&[vec![1]]).unwrap();
            let context=SourcePointerContext::new(&plan,Tensor::zeros([1,count,2],&device),
                &[SourcePointerDocument{row:0,document:0,first_token:0,text,token_offsets:&covers}],
                Tensor::zeros([2],&device)).unwrap();
            let mut reversed=0;
            for a in 0..count {for b in 0..count {for x in 0..=text.len() {for y in 0..=text.len() {
                let start=PointerEndpoint{token:a,byte_offset:x};let end=PointerEndpoint{token:b,byte_offset:y};
                let expected=context.raw_offset(0,start).zip(context.raw_offset(0,end)).filter(|&(s,e)|
                    context.legal(0,0,start)&&context.legal(0,0,end)&&s<e
                    &&covers.iter().any(|&(first,last)|first<e&&s<last));
                assert_eq!(context.coherent_span(0,0,start,end),expected,
                    "raw order, not token-index order, defines coherence: {covers:?}, {start:?}..{end:?}");
                if let Some((s,e))=expected {
                    assert!(context.span_endpoints(0,0,s,e).contains(&[start,end]),
                        "canonical event must retain every disjoint legal address");
                    reversed+=usize::from(a>b);
                }
            }}}}
            assert!(reversed>0,"fixture exercises legal reversed-token aliases");
        }
    }
}
