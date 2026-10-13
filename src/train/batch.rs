//! Device batches: documents placed one per row or packed several per row, the slot plan of the provided
//! entities and the gold targets.
//!
//! Packing keeps every document separate through the batch layout (`doc_start`/`doc_end` per position): every
//! encoder operator limits attention, recurrence, wavelet and n-gram context to the document, and slots only read
//! their own document.

use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::{BatchLayout, DocumentLayout};
use dre_relations::{
    Candidates, DocumentEntities, Entity, GoldRelation, PlanError, RelationTargets, SlotPlan, SlotTensors, TokenSpan,
};

use crate::train::multilingual_sampling::padded_length;
use crate::train::synthetic::Example;

/// One document of a row: token ids and the mention token spans of each entity (document-relative).
#[derive(Debug, Clone, Copy)]
pub struct DocumentInput<'a> {
    pub ids: &'a [u32],
    pub entities: &'a [Vec<TokenSpan>],
}

/// Encoder and slot inputs of a batch (no targets).
#[derive(Debug, Clone)]
pub struct BatchInputs {
    pub layout: BatchLayout,
    /// `[B, T]`, padded with `pad_id`; never modified after upload.
    pub input_ids: Tensor<2, Int>,
    /// Host copy of `input_ids`, row-major.
    pub host_ids: Vec<i32>,
    pub plan: SlotPlan,
    pub slots: SlotTensors,
}

impl BatchInputs {
    /// `rows[row]` lists the documents packed into that row, in order; every row is padded to `tokens`.
    pub fn new(rows: &[Vec<DocumentInput<'_>>], tokens: usize, pad_id: u32, device: &Device) -> Result<Self, PlanError> {
        let lengths: Vec<Vec<usize>> =
            rows.iter().map(|documents| documents.iter().map(|document| document.ids.len()).collect()).collect();
        let host = DocumentLayout::packed(lengths, tokens);
        let mut host_ids = vec![pad_id as i32; rows.len() * tokens];
        for (row, documents) in rows.iter().enumerate() {
            let used: usize = documents.iter().map(|document| document.ids.len()).sum();
            assert!(used <= tokens, "row {row} has {used} tokens, batch length {tokens}");
            let ids = documents.iter().flat_map(|document| document.ids.iter());
            for (position, &id) in ids.enumerate() {
                host_ids[row * tokens + position] = id as i32;
            }
        }
        let documents: Vec<Vec<DocumentEntities>> = rows
            .iter()
            .map(|documents| {
                documents
                    .iter()
                    .map(|document| DocumentEntities {
                        entities: document.entities.iter().map(|mentions| Entity::provided(mentions.clone())).collect(),
                    })
                    .collect()
            })
            .collect();
        let plan = SlotPlan::new(&host, &documents, &Candidates::AllOrderedPairs)?;
        let slots = plan.tensors(device);
        let input_ids = Tensor::from_data(TensorData::new(host_ids.clone(), [rows.len(), tokens]), device);
        Ok(Self { layout: BatchLayout::new(host, device), input_ids, host_ids, plan, slots })
    }

    /// The same batch on the plain (non-autodiff) device.
    pub fn without_autodiff(&self) -> Self {
        Self {
            layout: BatchLayout {
                host: self.layout.host.clone(),
                doc_start: self.layout.doc_start.clone().inner(),
                doc_end: self.layout.doc_end.clone().inner(),
                valid: self.layout.valid.clone().inner(),
            },
            input_ids: self.input_ids.clone().inner(),
            host_ids: self.host_ids.clone(),
            plan: self.plan.clone(),
            slots: self.slots.without_autodiff(),
        }
    }
}

/// Shape and target settings shared by every batch of a run.
#[derive(Debug, Clone, Copy)]
pub struct BatchSettings {
    pub length_bucket: usize,
    /// Longest padded row: the longest document without packing, the packed row capacity with packing.
    pub row_tokens: usize,
    pub labels: usize,
    pub no_relation_label: usize,
    pub no_relation_weight: f32,
    pub pad_id: u32,
    /// Pack documents into rows of at most `row_tokens` tokens (first fit, longest first) instead of one
    /// document per row.
    pub pack_documents: bool,
}

/// Rows of example indices: one per row, or first-fit-decreasing packing into rows of `capacity` tokens.
pub fn place_documents(lengths: &[usize], capacity: usize, pack: bool) -> Vec<Vec<usize>> {
    if !pack {
        return (0..lengths.len()).map(|index| vec![index]).collect();
    }
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(lengths[index]));
    let mut rows: Vec<(usize, Vec<usize>)> = Vec::new();
    for index in order {
        match rows.iter_mut().find(|(used, _)| used + lengths[index] <= capacity) {
            Some((used, documents)) => {
                *used += lengths[index];
                documents.push(index);
            }
            None => rows.push((lengths[index], vec![index])),
        }
    }
    rows.into_iter().map(|(_, documents)| documents).collect()
}

/// A training or evaluation batch of synthetic examples.
#[derive(Debug, Clone)]
pub struct Batch {
    pub inputs: BatchInputs,
    pub targets: RelationTargets,
    /// `placement[row][document]`: index into the examples the batch was built from.
    pub placement: Vec<Vec<usize>>,
}

impl Batch {
    /// Rows are padded to the longest row rounded up to `length_bucket` (at most `row_tokens`).
    pub fn new(examples: &[&Example], settings: &BatchSettings, device: &Device) -> Result<Self, PlanError> {
        let lengths: Vec<usize> = examples.iter().map(|example| example.tokens()).collect();
        let placement = place_documents(&lengths, settings.row_tokens, settings.pack_documents);
        let longest = placement.iter().map(|row| row.iter().map(|&i| lengths[i]).sum::<usize>()).max().unwrap_or(1);
        let tokens = padded_length(longest, settings.length_bucket, settings.row_tokens);
        let rows: Vec<Vec<DocumentInput<'_>>> = placement
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&index| DocumentInput { ids: examples[index].tokenized.ids(), entities: &examples[index].entities })
                    .collect()
            })
            .collect();
        let inputs = BatchInputs::new(&rows, tokens, settings.pad_id, device)?;
        let gold: Vec<GoldRelation> = placement
            .iter()
            .enumerate()
            .flat_map(|(row, documents)| {
                documents.iter().enumerate().flat_map(move |(document, &index)| {
                    examples[index].relations.iter().map(move |relation| GoldRelation {
                        row,
                        document,
                        subject: relation.subject,
                        object: relation.object,
                        label: relation.label,
                        evidence: Some(relation.evidence),
                    })
                })
            })
            .collect();
        let targets = RelationTargets::new(
            &inputs.plan,
            &gold,
            settings.labels,
            settings.no_relation_label,
            settings.no_relation_weight,
        )?;
        Ok(Self { inputs, targets, placement })
    }

    /// The example of a `(row, document)` of the batch.
    pub fn example<'a>(&self, examples: &[&'a Example], row: usize, document: usize) -> &'a Example {
        examples[self.placement[row][document]]
    }
}
