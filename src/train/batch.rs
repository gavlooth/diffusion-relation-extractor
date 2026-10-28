//! Native document layout, token IDs and provided-entity slot inputs.

use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::{BatchLayout, DocumentLayout};
use dre_relations::{Candidates, DocumentEntities, Entity, PlanError, SlotPlan, SlotTensors, TokenSpan};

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
            layout: self.layout.without_autodiff(),
            input_ids: self.input_ids.clone().inner(),
            host_ids: self.host_ids.clone(),
            plan: self.plan.clone(),
            slots: self.slots.without_autodiff(),
        }
    }
}

