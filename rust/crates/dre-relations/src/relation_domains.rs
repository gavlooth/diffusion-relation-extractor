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
    document_label_counts: Vec<Vec<usize>>,
    excluded_table: Tensor<2, Bool>,
    query_domains: Tensor<1, Int>,
    pub(crate) shape: [usize; 3],
}

fn build_mask_tables(
    rows: &[Vec<(std::ops::Range<usize>, usize)>],
    sets: &[Vec<usize>],
    batch: usize,
    queries: usize,
    labels: usize,
    device: &Device,
) -> (Tensor<2, Bool>, Tensor<1, Int>) {
    let mut table = Vec::with_capacity(sets.len() * labels);
    for allowed in sets {
        for label in 0..labels {
            table.push(allowed.binary_search(&label).is_err());
        }
    }
    let excluded_table = boolean(table, [sets.len(), labels], device);
    let mut query_domains = vec![0i32; batch * queries];
    for (row, ranges) in rows.iter().enumerate() {
        for (range, domain) in ranges {
            let domain = i32::try_from(*domain).expect("domain count fits i32");
            for q in range.clone() {
                query_domains[row * queries + q] = domain;
            }
        }
    }
    let query_domains = crate::plan::int(query_domains, [batch * queries], device);
    (excluded_table, query_domains)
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
        let (excluded_table, query_domains) = build_mask_tables(&rows, &sets, plan.batch(), plan.slots_per_row(), labels, device);
        let document_label_counts=(0..plan.batch()).map(|row|(0..plan.documents_in_row(row))
            .map(|document|supplied.get(&(row,document)).map_or(1,Vec::len)).collect()).collect();
        Ok(Self {rows,labels:sets,document_label_counts,excluded_table,query_domains,shape:[plan.batch(),plan.slots_per_row(),labels]})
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
        let rows: Vec<_> = context.slot_documents.iter().map(|owners| {
            let mut ranges=Vec::new();let mut first=0;
            while first<owners.len() {
                let valid=owners[first].is_some();let last=first+owners[first..].iter().take_while(|document|document.is_some()==valid).count();
                ranges.push((first..last,usize::from(valid)));first=last;
            }
            ranges
        }).collect();
        let sets=vec![vec![no_relation],(0..labels).collect::<Vec<_>>()];
        let (excluded_table, query_domains) = build_mask_tables(&rows, &sets, batch, queries, labels, &device);
        let document_label_counts=context.document_ranges.iter().map(|documents|vec![labels;documents.len()]).collect();
        Self {rows,labels:sets,document_label_counts,excluded_table,query_domains,shape:[batch,queries,labels]}
    }

    pub(crate) fn document_label_counts(&self) -> &[Vec<usize>] {&self.document_label_counts}

    pub fn labels(&self, row: usize, query: usize) -> &[usize] {
        let domain = self.rows[row].iter().find(|(range, _)| range.contains(&query))
            .expect("query is outside relation domains").1;
        &self.labels[domain]
    }

    pub fn contains(&self, row: usize, query: usize, label: usize) -> bool {
        self.labels(row, query).binary_search(&label).is_ok()
    }

    pub fn without_autodiff(&self) -> Self {
        Self {
            excluded_table: self.excluded_table.clone().inner(),
            query_domains: self.query_domains.clone().inner(),
            ..self.clone()
        }
    }

    pub fn mask_logits(&self, logits: Tensor<3>) -> Tensor<3> {
        let [batch, queries, labels] = self.shape;
        assert_eq!(logits.dims(), self.shape, "relation logits do not match schema domains");
        if batch == 0 || queries == 0 { return logits; }
        let excluded = self.excluded_table.clone().inner();
        let domains = self.query_domains.clone().inner();
        let mask = excluded.select(0, domains).reshape([batch, queries, labels]);
        let mask = if logits.device().is_autodiff() { mask.autodiff() } else { mask };
        logits.mask_fill(mask, f32::NEG_INFINITY)
    }
}
