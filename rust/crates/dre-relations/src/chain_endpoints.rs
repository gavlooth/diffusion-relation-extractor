//! Translate endpoint coordinates between the physical source and the document's
//! circuit. Token order is unchanged, and NONE remains the last positive class.
use burn::prelude::*;

use crate::chain_circuit::{CHAIN_FIELDS, ChainDocument, ChainEvidence, FieldEvidence, TupleSet};
use crate::plan::{boolean, int};
use crate::pointer::PointerEndpoint;

#[derive(Clone, Debug)]
pub(crate) struct EndpointLayout {
    pub(crate) physical: usize,
    pub(crate) width: usize,
    // Starting physical token and number of real tokens, in chain document order.
    spans: Vec<(usize, usize)>,
}

impl EndpointLayout {
    pub(crate) fn new(physical: usize, spans: Vec<(usize, usize)>) -> Self {
        let width = spans.iter().map(|&(_, len)| len).max().unwrap_or(0) + 1;
        Self {
            physical,
            width,
            spans,
        }
    }

    /// Keep the physical coordinates and find the shorter compact width.
    pub(crate) fn subset(&self, listed: &[usize]) -> Self {
        Self::new(
            self.physical,
            listed.iter().map(|&d| self.spans[d]).collect(),
        )
    }

    pub(crate) fn shares_physical_axis(&self) -> bool {
        self.width == self.physical && self.spans.iter().all(|&(start, _)| start == 0)
    }

    fn local_token(&self, d: usize, token: usize) -> Option<usize> {
        assert!(token <= self.physical, "endpoint outside physical support");
        match token {
            token if token == self.physical => Some(self.width), // inactive
            token if token + 1 == self.physical => Some(self.width - 1), // NONE
            token => {
                let (start, len) = self.spans[d];
                token.checked_sub(start).filter(|&token| token < len)
            }
        }
    }

    pub(crate) fn physical_token(&self, d: usize, token: usize) -> usize {
        match token {
            token if token == self.width => self.physical,
            token if token + 1 == self.width => self.physical - 1,
            token => {
                let (start, len) = self.spans[d];
                assert!(token < len, "sampled an endpoint outside its document");
                start + token
            }
        }
    }

    pub(crate) fn point(&self, d: usize, point: PointerEndpoint) -> Option<PointerEndpoint> {
        assert!(
            point.token < self.physical,
            "byte alias outside physical support"
        );
        self.local_token(d, point.token)
            .map(|token| PointerEndpoint { token, ..point })
    }

    pub(crate) fn fields(
        &self,
        d: usize,
        fields: &[FieldEvidence; CHAIN_FIELDS],
    ) -> [FieldEvidence; CHAIN_FIELDS] {
        std::array::from_fn(|f| {
            if f == 0 {
                fields[0].clone()
            } else {
                match &fields[f] {
                    FieldEvidence::Hidden => FieldEvidence::Hidden,
                    FieldEvidence::Values(values) => FieldEvidence::Values(
                        values
                            .iter()
                            .filter_map(|&t| self.local_token(d, t))
                            .collect(),
                    ),
                    FieldEvidence::EndpointValues(points) => FieldEvidence::EndpointValues(
                        points.iter().filter_map(|&p| self.point(d, p)).collect(),
                    ),
                }
            }
        })
    }

    pub(crate) fn evidence(&self, evidence: &[ChainEvidence]) -> Vec<ChainEvidence> {
        assert_eq!(evidence.len(), self.spans.len());
        evidence
            .iter()
            .enumerate()
            .map(|(d, e)| {
                let pairs = |pairs: &[[PointerEndpoint; 2]]| -> Vec<_> {
                    pairs
                        .iter()
                        .filter_map(|&[a, b]| Some([self.point(d, a)?, self.point(d, b)?]))
                        .collect()
                };
                let sets = |sets: &[TupleSet]| -> Vec<_> {
                    sets.iter()
                        .filter_map(|set| {
                            let subjects = pairs(&set.subjects);
                            let objects = pairs(&set.objects);
                            if subjects.is_empty() || objects.is_empty() {
                                return None;
                            }
                            Some(TupleSet {
                                relations: set.relations.clone(),
                                subjects,
                                objects,
                            })
                        })
                        .collect()
                };
                ChainEvidence {
                    fields: e
                        .fields
                        .iter()
                        .map(|fields| self.fields(d, fields))
                        .collect(),
                    absent: sets(&e.absent),
                    slot_absent: e
                        .slot_absent
                        .iter()
                        .map(|sets_at_slot| sets(sets_at_slot))
                        .collect(),
                    supplied_endpoint_mentions: e
                        .supplied_endpoint_mentions
                        .as_ref()
                        .map(|mentions| pairs(mentions)),
                    slot_endpoint_pairs: e
                        .slot_endpoint_pairs
                        .iter()
                        .map(|roles| roles.each_ref().map(|role| role.as_deref().map(pairs)))
                        .collect(),
                    ordered_endpoints: e.ordered_endpoints,
                }
            })
            .collect()
    }

    /// Source row and token indices for the compact document rectangle. Invalid
    /// padding addresses NONE and is then masked, so gathers always stay in range.
    pub(crate) fn source_indices(
        &self,
        documents: &[ChainDocument],
        device: &Device,
    ) -> (Tensor<1, Int>, Tensor<3, Bool>) {
        let mut indices = Vec::new();
        let mut padding = Vec::new();
        for (d, document) in documents.iter().enumerate() {
            let (start, len) = self.spans[d];
            for token in 0..self.width {
                indices.push(
                    (document.row * self.physical
                        + if token < len {
                            start + token
                        } else {
                            self.physical - 1
                        }) as i32,
                );
                padding.push(token >= len && token + 1 != self.width);
            }
        }
        let count = documents.len();
        (
            int(indices, [count * self.width], device),
            boolean(padding, [count, self.width, 1], device),
        )
    }

    pub(crate) fn slot_indices(
        &self,
        documents: &[ChainDocument],
        queries: usize,
        slots: usize,
        device: &Device,
    ) -> (Tensor<1, Int>, Tensor<3, Bool>) {
        let mut slots_base = Vec::new();
        let mut tokens = Vec::new();
        let mut padding = Vec::new();
        for (d, document) in documents.iter().enumerate() {
            let (start, len) = self.spans[d];
            for at in 0..slots {
                let slot = document
                    .slots
                    .get(at.min(document.slots.len().saturating_sub(1)))
                    .copied()
                    .unwrap_or(0);
                slots_base.push(((document.row * queries + slot) * self.physical) as i32);
            }
            for token in 0..self.width {
                tokens.push(if token < len {
                    start + token
                } else {
                    self.physical - 1
                } as i32);
                padding.push(token >= len && token + 1 != self.width);
            }
        }
        let count = documents.len();
        let base = int(slots_base, [count, slots, 1], device);
        let tokens = int(tokens, [count, 1, self.width], device);
        let indices = (base + tokens).reshape([count * slots * self.width]);
        (indices, boolean(padding, [count, 1, self.width], device))
    }

    /// Expand only the public marginal/held-law readout back to physical token
    /// coordinates. Unlisted slots, padding and other source documents keep fill.
    pub(crate) fn unpack(
        &self,
        docs: &[ChainDocument],
        rows: usize,
        queries: usize,
        values: Tensor<4>,
        fill: f32,
    ) -> Tensor<4> {
        use burn::tensor::IndexingUpdateOp;

        let [documents, slots, width, channels] = values.dims();
        assert_eq!(width, self.width);
        let device = values.device();
        let output = Tensor::<2>::full(
            [rows * queries * self.physical, channels],
            fill,
            (&device, values.dtype()),
        );
        let mut source = Vec::new();
        let mut target = Vec::new();
        for (d, document) in docs.iter().enumerate() {
            let (start, len) = self.spans[d];
            for (s, &q) in document.slots.iter().enumerate() {
                let src = (d * slots + s) * width;
                let dst = (document.row * queries + q) * self.physical;
                source.extend((0..len).map(|token| (src + token) as i32));
                target.extend((0..len).map(|token| (dst + start + token) as i32));
                source.push((src + width - 1) as i32); // NONE
                target.push((dst + self.physical - 1) as i32);
            }
        }
        let n = source.len();
        if n == 0 {
            return output.reshape([rows, queries, self.physical, channels]);
        }
        let kept = values
            .reshape([documents * slots * width, channels])
            .select(0, int(source, [n], &device));
        output
            .select_assign(0, int(target, [n], &device), kept, IndexingUpdateOp::Assign)
            .reshape([rows, queries, self.physical, channels])
    }
}
