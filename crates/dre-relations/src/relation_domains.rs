//! Legal relation sets of each document, read by the head (domain masking of ψ) and
//! by extraction. One set per document rather than per slot; slot runs of a row
//! carry their document's set.
use burn::prelude::*;

use crate::plan::boolean;
use crate::pointer::SourcePointerContext;

/// Reusable legal relation sets, one per document rather than one per query.
/// Query runs carry their own document domain, including interleaved slot layouts.
#[derive(Debug, Clone)]
pub struct RelationDomains {
    pub(crate) rows: Vec<Vec<(std::ops::Range<usize>, usize)>>,
    pub(crate) labels: Vec<Vec<usize>>,
    pub(crate) excluded: Vec<Tensor<3, Bool>>,
    pub(crate) shape: [usize; 3],
}

impl RelationDomains {
    pub fn new(plan: &crate::SlotPlan, documents: &[(usize, usize, Vec<usize>)],
        labels: usize, no_relation: usize, device: &Device) -> Result<Self, String> {
        if labels == 0 || no_relation >= labels {
            return Err("relation domain requires an in-range NO_RELATION".into());
        }
        let mut supplied = std::collections::BTreeMap::new();
        for (row, document, allowed) in documents {
            if *row >= plan.batch() || supplied.contains_key(&(*row, *document)) {
                return Err("relation domain document is repeated or outside the batch".into());
            }
            let mut allowed = allowed.clone();
            allowed.sort_unstable();
            if allowed.is_empty() || allowed.iter().any(|&label| label >= labels)
                || allowed.windows(2).any(|pair| pair[0] == pair[1])
                || allowed.binary_search(&no_relation).is_err() {
                return Err("relation domain needs unique in-range labels including NO_RELATION".into());
            }
            supplied.insert((*row, *document), allowed);
        }
        let mut sets = vec![vec![no_relation]];
        let mut rows = Vec::with_capacity(plan.batch());
        for (row, slots) in plan.rows().iter().enumerate() {
            let mut ranges = Vec::new();
            let mut first = 0;
            while first < slots.len() {
                let document = slots[first].document;
                let end = first + slots[first..].iter().take_while(|slot| slot.document == document).count();
                let allowed = supplied.get(&(row, document))
                    .ok_or_else(|| format!("missing relation domain for row {row} document {document}"))?;
                let domain = sets.iter().position(|set| set == allowed).unwrap_or_else(|| {
                    sets.push(allowed.clone());
                    sets.len() - 1
                });
                ranges.push((first..end, domain));
                first = end;
            }
            if first < plan.slots_per_row() {
                ranges.push((first..plan.slots_per_row(), 0));
            }
            rows.push(ranges);
        }
        let excluded = sets.iter().map(|allowed| {
            boolean((0..labels).map(|label| allowed.binary_search(&label).is_err()).collect(),
                [1, 1, labels], device)
        }).collect();
        Ok(Self {rows,labels:sets,excluded,shape:[plan.batch(),plan.slots_per_row(),labels]})
    }

    /// An explicit single-schema domain for mathematical and diagnostic consumers.
    pub fn all(plan: &crate::SlotPlan, labels: usize, no_relation: usize, device: &Device) -> Self {
        let documents = (0..plan.batch()).flat_map(|row|
            (0..plan.documents_in_row(row)).map(move |document|
                (row, document, (0..labels).collect()))).collect::<Vec<_>>();
        Self::new(plan, &documents, labels, no_relation, device).expect("explicit full relation domain")
    }

    /// Explicit full semantic relation support for standalone circuit oracles.
    /// Production supplies its native schema domains instead.
    pub fn all_source(context:&SourcePointerContext,labels:usize,no_relation:usize)->Self {
        assert!(labels>0&&no_relation<labels);let [batch,queries,_]=context.outside.dims();let device=context.values.device();
        let rows=context.slot_documents.iter().map(|owners| {
            let mut ranges=Vec::new();let mut first=0;
            while first<owners.len() {
                let valid=owners[first].is_some();let last=first+owners[first..].iter().take_while(|document|document.is_some()==valid).count();
                ranges.push((first..last,usize::from(valid)));first=last;
            }
            ranges
        }).collect();
        let sets=vec![vec![no_relation],(0..labels).collect::<Vec<_>>()];
        let excluded=sets.iter().map(|allowed|boolean((0..labels).map(|label|allowed.binary_search(&label).is_err()).collect(),[1,1,labels],&device)).collect();
        Self {rows,labels:sets,excluded,shape:[batch,queries,labels]}
    }

    pub fn labels(&self, row: usize, query: usize) -> &[usize] {
        let domain = self.rows[row].iter().find(|(range, _)| range.contains(&query))
            .expect("query is outside relation domains").1;
        &self.labels[domain]
    }

    pub fn contains(&self, row: usize, query: usize, label: usize) -> bool {
        self.labels(row, query).binary_search(&label).is_ok()
    }

    pub fn mask_logits(&self, logits: Tensor<3>) -> Tensor<3> {
        assert_eq!(logits.dims(), self.shape, "relation logits do not match schema domains");
        if self.shape[1] == 0 { return logits; }
        let mut rows = Vec::with_capacity(self.shape[0]);
        for (row, ranges) in self.rows.iter().enumerate() {
            let mut pieces = Vec::with_capacity(ranges.len());
            for (range, domain) in ranges {
                let values = logits.clone().slice([row..row + 1, range.clone()]);
                let mask = self.excluded[*domain].clone().expand(values.dims());
                pieces.push(values.mask_fill(mask, f32::NEG_INFINITY));
            }
            rows.push(if pieces.len() == 1 { pieces.pop().unwrap() } else { Tensor::cat(pieces, 1) });
        }
        if rows.len() == 1 { rows.pop().unwrap() } else { Tensor::cat(rows, 0) }
    }
}
