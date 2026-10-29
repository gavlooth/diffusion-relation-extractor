//! Host-side plan of a relation batch (spec §5, §6.2): provided entities with their mention spans, the directed
//! candidate slots built from them, the graph neighbor lists among slots, and the device index tensors the modules
//! read.
//!
//! Slots are laid out as `[B, M]`: row `b` of the token batch owns the slots of every document packed into it, in
//! document order, and `M` is the largest slot count of any row. Rows with fewer slots are padded; padded slots
//! have `slot_valid = 0`, produce exactly zero outputs and are never a graph neighbor of a real slot.

use std::collections::HashSet;
use std::fmt;

use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::DocumentLayout;

/// Number of mention-distance buckets in the pair feature `phi` (§5): distances 0, 1, 2, 3, 4 each get a bucket,
/// then one bucket per power of two (5–7, 8–15, …, 512–1023), and 1024 or more share the last bucket.
pub const DISTANCE_BUCKETS: usize = 14;

/// Positions outside the union of requested source ranges. Empty half-open ranges add no positions.
pub(crate) fn source_union_missing(batch:usize,tokens:usize,
    ranges:impl IntoIterator<Item=(usize,usize,usize)>,device:&Device)->Tensor<3,Bool> {
    let mut difference=vec![0isize;batch*(tokens+1)];
    for (row,start,end) in ranges {
        assert!(row<batch&&start<=end&&end<=tokens,"source range is outside its physical row");
        difference[row*(tokens+1)+start]+=1;
        difference[row*(tokens+1)+end]-=1;
    }
    let mut missing=Vec::with_capacity(batch*tokens);
    for row in 0..batch {
        let mut count=0isize;
        for token in 0..tokens {count+=difference[row*(tokens+1)+token];missing.push(count==0);}
    }
    boolean(missing,[batch,tokens,1],device)
}

/// Half-open token span `[start, end)` relative to the first token of its document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TokenSpan {
    pub start: usize,
    pub end: usize,
}

impl TokenSpan {
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

/// Smallest token interval covering the nonempty raw interval.
/// Leading empty byte pieces belong to the character beginning at their raw position.
pub fn raw_covers_to_tokens(covers:impl Iterator<Item=(usize,usize)>,start:usize,end:usize)->Option<TokenSpan> {
    if start>=end {return None;}
    let mut overlapping=covers.enumerate().filter(|&(_, (cover_start,cover_end))| {
        if cover_start==cover_end {start<=cover_start&&cover_start<end}
        else {cover_start<end&&cover_end>start}
    });
    let first=overlapping.next()?.0;
    let last=overlapping.last().map_or(first,|(index,_)|index);
    Some(TokenSpan::new(first,last+1))
}

/// One provided entity: one or more mention spans, an optional known type and the confidence that it exists
/// (1 for provided entities; the span proposer of end-to-end mode supplies lower values).
#[derive(Debug, Clone, PartialEq)]
pub struct Entity {
    pub mentions: Vec<TokenSpan>,
    pub entity_type: Option<usize>,
    pub confidence: f32,
}

impl Entity {
    /// A provided entity with unknown type and confidence 1.
    pub fn provided(mentions: Vec<TokenSpan>) -> Self {
        Self { mentions, entity_type: None, confidence: 1.0 }
    }
}

/// The entities of one document.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DocumentEntities {
    pub entities: Vec<Entity>,
}

/// Which directed `(subject, object)` entity pairs become annotation slots.
#[derive(Debug, Clone)]
pub enum Candidates {
    /// Every ordered pair of distinct entities of each document: `M = n(n-1)` per document.
    AllOrderedPairs,
    /// Pairs from a pair proposer, indexed `[row][document]`, as `(subject, object)` entity indices.
    Supplied(Vec<Vec<Vec<(usize, usize)>>>),
}

/// A directed candidate slot: entity indices are positions in the document's [`DocumentEntities::entities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Slot {
    pub row: usize,
    pub document: usize,
    pub subject: usize,
    pub object: usize,
}

/// Invalid entity or candidate input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    RowCount { expected: usize, found: usize },
    DocumentCount { row: usize, expected: usize, found: usize },
    EntityWithoutMentions { row: usize, document: usize, entity: usize },
    MentionOutsideDocument { row: usize, document: usize, entity: usize, span: TokenSpan, document_length: usize },
    CandidateEntityMissing { row: usize, document: usize, pair: (usize, usize), entities: usize },
    CandidateSamePair { row: usize, document: usize, entity: usize },
    CandidateRepeated { row: usize, document: usize, pair: (usize, usize) },
    GoldRelationOutsideBatch { row: usize, document: usize },
    GoldLabelOutOfRange { label: usize, labels: usize },
    GoldEvidenceOutsideDocument { row: usize, document: usize, span: TokenSpan },
    GoldPairRepeated { row: usize, document: usize, pair: (usize, usize) },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowCount { expected, found } => {
                write!(f, "entity input has {found} rows but the batch has {expected}")
            }
            Self::DocumentCount { row, expected, found } => {
                write!(f, "row {row}: entity input has {found} documents but the layout has {expected}")
            }
            Self::EntityWithoutMentions { row, document, entity } => {
                write!(f, "row {row} document {document}: entity {entity} has no mention")
            }
            Self::MentionOutsideDocument { row, document, entity, span, document_length } => write!(
                f,
                "row {row} document {document}: entity {entity} mention [{}, {}) is empty or outside the \
                 {document_length}-token document",
                span.start, span.end
            ),
            Self::CandidateEntityMissing { row, document, pair, entities } => write!(
                f,
                "row {row} document {document}: candidate {pair:?} names an entity outside 0..{entities}"
            ),
            Self::CandidateSamePair { row, document, entity } => {
                write!(f, "row {row} document {document}: candidate pairs entity {entity} with itself")
            }
            Self::CandidateRepeated { row, document, pair } => {
                write!(f, "row {row} document {document}: candidate {pair:?} appears more than once")
            }
            Self::GoldRelationOutsideBatch { row, document } => {
                write!(f, "gold relation names row {row} document {document}, which the batch does not have")
            }
            Self::GoldLabelOutOfRange { label, labels } => {
                write!(f, "gold label {label} is outside the {labels} relation labels")
            }
            Self::GoldEvidenceOutsideDocument { row, document, span } => write!(
                f,
                "row {row} document {document}: gold evidence [{}, {}) is empty or outside the document",
                span.start, span.end
            ),
            Self::GoldPairRepeated { row, document, pair } => write!(
                f,
                "row {row} document {document}: pair {pair:?} has more than one gold label (labels are mutually \
                 exclusive per directed pair, spec §5)"
            ),
        }
    }
}

impl std::error::Error for PlanError {}

#[derive(Debug, Clone)]
struct PlannedEntity {
    /// Indices into `SlotPlan::mentions`.
    mentions: Vec<usize>,
    entity_type: Option<usize>,
    confidence: f32,
    /// Document-relative start positions of the mentions, for the distance feature.
    mention_starts: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
struct PlannedMention {
    row: usize,
    /// First and last token positions in the row (inclusive).
    first: usize,
    last: usize,
}

/// Execution-only query-axis padding. Real query counts remain in `SlotPlan::rows`.
pub fn query_axis_bucket(queries: usize) -> usize {
    if queries == 0 { 0 } else { queries.max(64).checked_next_power_of_two().expect("query axis fits usize") }
}

/// Reuse pair-round GPU compilation/autotuning shapes without rounding a row up to a power of two.
pub const PAIR_SLOT_GRANULE:usize=128;

/// Pair execution groups use this axis; the caller limits padding before grouping unequal rows.
pub fn pair_axis_bucket(slots:usize)->usize {
    slots.div_ceil(PAIR_SLOT_GRANULE).checked_mul(PAIR_SLOT_GRANULE).expect("pair axis fits usize")
}

/// The slot layout of one batch. Built once on the host; [`SlotPlan::tensors`] uploads its index tensors.
#[derive(Debug, Clone)]
pub struct SlotPlan {
    batch: usize,
    tokens: usize,
    slots_per_row: usize,
    rows: Vec<Vec<Slot>>,
    /// `[row][document]` first and last token positions in the row (inclusive).
    document_ranges: Vec<Vec<(usize, usize)>>,
    /// `[row][document]` index of the document's first entity in `entities`.
    entity_offsets: Vec<Vec<usize>>,
    entities: Vec<PlannedEntity>,
    mentions: Vec<PlannedMention>,
    /// Per flat slot `row * M + m`: known-entity-sharing neighbors and self; unknown queries are self-only.
    neighbors: Vec<Vec<usize>>,
    source_queries: bool,
}

impl SlotPlan {
    /// Builds supplied-entity candidates. `documents` must match the packed layout.
    pub fn new(layout:&DocumentLayout,documents:&[Vec<DocumentEntities>],candidates:&Candidates)->Result<Self,PlanError>{
        Self::build(layout,documents,candidates,false)
    }

    /// Actual decoded pairs may name the same entity twice; only declared relation rules
    /// decide whether such a fact is allowed. Duplicate compute pairs remain an input error.
    pub fn new_resolved(layout:&DocumentLayout,documents:&[Vec<DocumentEntities>],
        pairs:Vec<Vec<Vec<(usize,usize)>>>)->Result<Self,PlanError>{
        Self::build(layout,documents,&Candidates::Supplied(pairs),true)
    }

    fn build(layout:&DocumentLayout,documents:&[Vec<DocumentEntities>],candidates:&Candidates,
        allow_self:bool)->Result<Self,PlanError>{
        let layout_rows = layout.documents_per_row();
        if documents.len() != layout_rows.len() {
            return Err(PlanError::RowCount { expected: layout_rows.len(), found: documents.len() });
        }
        if let Candidates::Supplied(pairs) = candidates
            && pairs.len() != layout_rows.len()
        {
            return Err(PlanError::RowCount { expected: layout_rows.len(), found: pairs.len() });
        }

        let mut document_ranges = Vec::with_capacity(layout_rows.len());
        let mut entity_offsets = Vec::with_capacity(layout_rows.len());
        let mut entities = Vec::new();
        let mut mentions = Vec::new();
        let mut rows = Vec::with_capacity(layout_rows.len());

        for (row, (lengths, row_documents)) in layout_rows.iter().zip(documents).enumerate() {
            if row_documents.len() != lengths.len() {
                return Err(PlanError::DocumentCount { row, expected: lengths.len(), found: row_documents.len() });
            }
            let mut ranges = Vec::with_capacity(lengths.len());
            let mut offsets = Vec::with_capacity(lengths.len());
            let mut row_slots = Vec::new();
            let mut position = 0usize;
            for (document, (&length, document_entities)) in lengths.iter().zip(row_documents).enumerate() {
                ranges.push((position, position + length - 1));
                offsets.push(entities.len());
                for (entity_index, entity) in document_entities.entities.iter().enumerate() {
                    if entity.mentions.is_empty() {
                        return Err(PlanError::EntityWithoutMentions { row, document, entity: entity_index });
                    }
                    let mut mention_indices = Vec::with_capacity(entity.mentions.len());
                    for span in &entity.mentions {
                        if span.is_empty() || span.end > length {
                            return Err(PlanError::MentionOutsideDocument {
                                row,
                                document,
                                entity: entity_index,
                                span: *span,
                                document_length: length,
                            });
                        }
                        mention_indices.push(mentions.len());
                        mentions.push(PlannedMention {
                            row,
                            first: position + span.start,
                            last: position + span.end - 1,
                        });
                    }
                    entities.push(PlannedEntity {
                        mentions: mention_indices,
                        entity_type: entity.entity_type,
                        confidence: entity.confidence,
                        mention_starts: entity.mentions.iter().map(|span| span.start).collect(),
                    });
                }

                let count = document_entities.entities.len();
                match candidates {
                    Candidates::AllOrderedPairs => {
                        for subject in 0..count {
                            for object in 0..count {
                                if subject != object {
                                    row_slots.push(Slot { row, document, subject, object });
                                }
                            }
                        }
                    }
                    Candidates::Supplied(pairs) => {
                        let row_pairs = &pairs[row];
                        if row_pairs.len() != lengths.len() {
                            return Err(PlanError::DocumentCount {
                                row,
                                expected: lengths.len(),
                                found: row_pairs.len(),
                            });
                        }
                        let mut seen = HashSet::new();
                        for &(subject, object) in &row_pairs[document] {
                            if subject >= count || object >= count {
                                return Err(PlanError::CandidateEntityMissing {
                                    row,
                                    document,
                                    pair: (subject, object),
                                    entities: count,
                                });
                            }
                            if subject == object && !allow_self {
                                return Err(PlanError::CandidateSamePair { row, document, entity: subject });
                            }
                            if !seen.insert((subject, object)) {
                                return Err(PlanError::CandidateRepeated { row, document, pair: (subject, object) });
                            }
                            row_slots.push(Slot { row, document, subject, object });
                        }
                    }
                }
                position += length;
            }
            document_ranges.push(ranges);
            entity_offsets.push(offsets);
            rows.push(row_slots);
        }

        let slots_per_row = rows.iter().map(Vec::len).max().unwrap_or(0);
        let neighbors = Self::neighbor_lists(&rows, slots_per_row);
        Ok(Self {
            batch: layout.batch(),
            tokens: layout.tokens(),
            slots_per_row,
            rows,
            document_ranges,
            entity_offsets,
            entities,
            mentions,
            neighbors,
            source_queries: false,
        })
    }

    /// Entity-independent annotation queries. Counts are per document, with no source-length truncation.
    /// Without known endpoints or ontology factors these queries have self-only graph neighborhoods.
    /// They still perform both exact whole-document source reads on every denoiser call.
    pub fn queries(layout: &DocumentLayout, counts: &[Vec<usize>]) -> Result<Self, PlanError> {
        let lengths = layout.documents_per_row();
        if counts.len() != lengths.len() {
            return Err(PlanError::RowCount {expected: lengths.len(), found: counts.len()});
        }
        let mut rows = Vec::with_capacity(lengths.len());
        let mut document_ranges = Vec::with_capacity(lengths.len());
        for (row, (documents, counts)) in lengths.iter().zip(counts).enumerate() {
            if documents.len() != counts.len() {
                return Err(PlanError::DocumentCount {row, expected: documents.len(), found: counts.len()});
            }
            let mut first = 0;
            let mut slots = Vec::new();
            let mut ranges = Vec::with_capacity(documents.len());
            for (document, (&length, &count)) in documents.iter().zip(counts).enumerate() {
                ranges.push((first, first + length - 1));
                first += length;
                slots.extend((0..count).map(|_| Slot {row, document, subject: usize::MAX, object: usize::MAX}));
            }
            rows.push(slots);
            document_ranges.push(ranges);
        }
        let slots_per_row = rows.iter().map(Vec::len).max().unwrap_or(0);
        let neighbors = Self::neighbor_lists(&rows, slots_per_row);
        Ok(Self {
            batch: layout.batch(), tokens: layout.tokens(), slots_per_row, rows, document_ranges,
            entity_offsets: lengths.iter().map(|documents| vec![0; documents.len()]).collect(),
            entities: Vec::new(), mentions: Vec::new(), neighbors, source_queries: true,
        })
    }

    pub fn is_source_query_plan(&self) -> bool {
        self.source_queries
    }

    /// Enlarges only the physical slot axis, retaining every real slot and its exact CSR neighbors.
    pub fn with_slot_padding(mut self, slots_per_row: usize) -> Self {
        assert!(slots_per_row >= self.slots_per_row, "slot padding cannot remove real queries");
        if slots_per_row == self.slots_per_row { return self; }
        let previous = self.slots_per_row;
        let mut neighbors: Vec<Vec<usize>> = (0..self.batch * slots_per_row).map(|slot| vec![slot]).collect();
        for (row, slots) in self.rows.iter().enumerate() {
            for slot in 0..slots.len() {
                neighbors[row * slots_per_row + slot] = self.neighbors[row * previous + slot].iter()
                    .map(|&neighbor| (neighbor / previous) * slots_per_row + neighbor % previous).collect();
            }
        }
        self.slots_per_row = slots_per_row;
        self.neighbors = neighbors;
        self
    }

    /// Same-document known-entity sharing plus self, without a cap. Unknown endpoints are not identities.
    fn neighbor_lists(rows: &[Vec<Slot>], slots_per_row: usize) -> Vec<Vec<usize>> {
        let mut neighbors = Vec::with_capacity(rows.len() * slots_per_row);
        for (row, slots) in rows.iter().enumerate() {
            // Each incidence list is already in ascending slot order. Avoid
            // appending both lists and sorting the same neighborhoods per slot.
            let mut by_entity: std::collections::HashMap<(usize, usize), Vec<usize>> = Default::default();
            for (m, slot) in slots.iter().enumerate() {
                for (role, entity) in [slot.subject, slot.object].into_iter().enumerate() {
                    if entity != usize::MAX && (role == 0 || entity != slot.subject) {
                        by_entity.entry((slot.document, entity)).or_default().push(m);
                    }
                }
            }
            let base = row * slots_per_row;
            for (m, slot) in slots.iter().enumerate() {
                let mut left = by_entity.get(&(slot.document, slot.subject)).map_or(&[][..], Vec::as_slice);
                let mut right = if slot.object == slot.subject { &[][..] }
                    else { by_entity.get(&(slot.document, slot.object)).map_or(&[][..], Vec::as_slice) };
                let mut list = Vec::with_capacity((left.len() + right.len()).max(1));
                while !left.is_empty() || !right.is_empty() {
                    let next = match (left.first(), right.first()) {
                        (Some(&a), Some(&b)) => a.min(b),
                        (Some(&a), None) => a,
                        (None, Some(&b)) => b,
                        (None, None) => unreachable!(),
                    };
                    list.push(base + next);
                    if left.first() == Some(&next) { left = &left[1..]; }
                    if right.first() == Some(&next) { right = &right[1..]; }
                }
                // A known endpoint's incidence list already contains self.
                if list.is_empty() { list.push(base + m); }
                neighbors.push(list);
            }
            neighbors.extend((slots.len()..slots_per_row).map(|m| vec![base + m]));
        }
        neighbors
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// `M`: the slot axis length of every `[B, M, …]` tensor.
    pub fn slots_per_row(&self) -> usize {
        self.slots_per_row
    }

    /// Number of real (non-padded) slots in the batch.
    pub fn slot_count(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// Real slots of each row, in slot order (slot `m` of row `b` is `rows()[b][m]`).
    pub fn rows(&self) -> &[Vec<Slot>] {
        &self.rows
    }

    /// The slot at `[row, m]`, or `None` for a padded slot.
    pub fn slot(&self, row: usize, m: usize) -> Option<&Slot> {
        self.rows.get(row).and_then(|slots| slots.get(m))
    }

    /// First and last token positions (inclusive) of a document in its row.
    pub fn document_range(&self, row: usize, document: usize) -> (usize, usize) {
        self.document_ranges[row][document]
    }

    /// Like [`SlotPlan::document_range`], `None` if the row or document does not exist.
    pub fn try_document_range(&self, row: usize, document: usize) -> Option<(usize, usize)> {
        self.document_ranges.get(row).and_then(|ranges| ranges.get(document)).copied()
    }

    /// Flat entity index (row of the entity table built by the pair encoder) of a document's entity.
    pub fn entity_index(&self, row: usize, document: usize, entity: usize) -> usize {
        debug_assert!(!self.source_queries,"source queries have no entity indices");
        debug_assert!(entity<self.entities.len()-self.entity_offsets[row][document],
            "document entity index is outside the flat entity bank");
        self.entity_offsets[row][document] + entity
    }

    /// Number of entities in the batch (rows of the entity table).
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    /// Number of source documents packed into one row.
    pub fn documents_in_row(&self, row: usize) -> usize {
        self.document_ranges[row].len()
    }

    /// Number of entities (span candidates in pointer mode) belonging to one document.
    pub fn document_entity_count(&self, row: usize, document: usize) -> usize {
        let start = self.entity_offsets[row][document];
        let end = self.entity_offsets[row].get(document + 1).copied()
            .or_else(|| self.entity_offsets.get(row + 1).and_then(|offsets| offsets.first()).copied())
            .unwrap_or(self.entities.len());
        end - start
    }

    /// Number of mentions in the batch.
    pub fn mention_count(&self) -> usize {
        self.mentions.len()
    }

    /// Neighbor list of flat slot `row * M + m`, itself included.
    pub fn neighbors(&self, flat_slot: usize) -> &[usize] {
        &self.neighbors[flat_slot]
    }

    /// Largest number of graph neighbors of any slot, not counting the slot itself.
    pub fn max_degree(&self) -> usize {
        self.neighbors.iter().map(|list| list.len() - 1).max().unwrap_or(0)
    }

    /// Number of directed entity-sharing edges between distinct slots.
    pub fn edge_count(&self) -> usize {
        self.neighbors.iter().map(|list| list.len() - 1).sum()
    }

    /// Dense `[B, M, M]` neighbor matrix (`true` = neighbor, diagonal included); a small-`M` test oracle only.
    pub fn dense_adjacency(&self) -> Vec<bool> {
        let m = self.slots_per_row;
        let mut dense = vec![false; self.batch * m * m];
        for (flat, list) in self.neighbors.iter().enumerate() {
            let row = flat / m;
            for &other in list {
                dense[flat * m + (other - row * m)] = true;
            }
        }
        dense
    }

    /// Bucket and direction of the closest mention pair of a slot (`direction = 1` if the object comes first).
    fn distance_feature(&self, slot: &Slot) -> (usize, usize) {
        let subject = &self.entities[self.entity_index(slot.row, slot.document, slot.subject)];
        let object = &self.entities[self.entity_index(slot.row, slot.document, slot.object)];
        let mut best: Option<(usize, usize)> = None;
        for &s in &subject.mention_starts {
            for &o in &object.mention_starts {
                let candidate = (s.abs_diff(o), usize::from(o < s));
                if best.is_none_or(|(distance, _)| candidate.0 < distance) {
                    best = Some(candidate);
                }
            }
        }
        let (distance, direction) = best.expect("entities have mentions");
        (distance_bucket(distance), direction)
    }

    /// Uploads the index tensors. A batch without any slot (no document with two entities) gets `M = 0`
    /// slot tensors, for which [`crate::AnnotationDenoiser::step`] and [`crate::AnnotationDenoiser::run`] return
    /// empty outputs.
    pub fn tensors(&self, device: &Device) -> SlotTensors {
        let (b, m, t) = (self.batch, self.slots_per_row, self.tokens);
        let n = b * m;
        debug_assert!(t<=i32::MAX as usize&&n<=i32::MAX as usize&&b*t<=i32::MAX as usize,
            "physical token and slot indices must fit the uploaded integer type");

        let mut slot_valid = vec![0.0f32; n];
        let mut slot_first = vec![0i32; n];
        let mut slot_last = vec![t as i32 - 1; n];
        let mut pair_entities = vec![0i32; n * 2];
        let mut subject_pointer = vec![-1i32; n];
        let mut object_pointer = vec![-1i32; n];
        let mut bucket = vec![0i32; n];
        let mut direction = vec![0i32; n];
        let mut confidence = vec![0.0f32; n * 2];
        for (row, slots) in self.rows.iter().enumerate() {
            for (k, slot) in slots.iter().enumerate() {
                let flat = row * m + k;
                debug_assert!(k<m&&slot.row==row,"slot owner is outside its physical row");
                let (first, last) = self.document_range(row, slot.document);
                debug_assert!(first<=last&&last<t,"slot document range is outside its source bank");
                slot_valid[flat] = 1.0;
                slot_first[flat] = first as i32;
                slot_last[flat] = last as i32;
                if !self.source_queries {
                    let s = self.entity_index(row, slot.document, slot.subject);
                    let o = self.entity_index(row, slot.document, slot.object);
                    debug_assert!(s<self.entities.len()&&o<self.entities.len(),"pair endpoint is outside the flat entity bank");
                    let (distance_bucket, slot_direction) = self.distance_feature(slot);
                    pair_entities[flat * 2] = s as i32;
                    pair_entities[flat * 2 + 1] = o as i32;
                    subject_pointer[flat] = slot.subject as i32;
                    object_pointer[flat] = slot.object as i32;
                    bucket[flat] = distance_bucket as i32;
                    direction[flat] = slot_direction as i32;
                    confidence[flat * 2] = self.entities[s].confidence;
                    confidence[flat * 2 + 1] = self.entities[o].confidence;
                }
            }
        }

        let mut graph_offsets = Vec::with_capacity(n + 1);
        let mut graph_edges = Vec::with_capacity(self.neighbors.iter().map(Vec::len).sum());
        graph_offsets.push(0i32);
        for list in &self.neighbors {
            debug_assert!(list.iter().all(|&other|other<n),"graph neighbor is outside the physical slot bank");
            graph_edges.extend(list.iter().map(|&other| i32::try_from(other).expect("graph slot index fits i32")));
            graph_offsets.push(i32::try_from(graph_edges.len()).expect("graph edge count fits i32"));
        }
        let edges = graph_edges.len();

        let mention_count = self.mentions.len();
        debug_assert!(mention_count<=i32::MAX as usize,"mention indices must fit the uploaded integer type");
        let span = self.mentions.iter().map(|mention| mention.last - mention.first + 1).max().unwrap_or(1);
        let mut mention_tokens = vec![0i32; mention_count * span];
        let mut mention_token_missing = vec![true; mention_count * span];
        let mut mention_boundaries = vec![0i32; mention_count * 2];
        for (index, mention) in self.mentions.iter().enumerate() {
            debug_assert!(mention.row<b&&mention.first<=mention.last&&mention.last<t,
                "mention gather is outside its physical source row");
            let base = mention.row * t;
            for (k, position) in (mention.first..=mention.last).enumerate() {
                mention_tokens[index * span + k] = (base + position) as i32;
                mention_token_missing[index * span + k] = false;
            }
            mention_boundaries[index * 2] = (base + mention.first) as i32;
            mention_boundaries[index * 2 + 1] = (base + mention.last) as i32;
        }
        // Whole pooling tiles are built here, never by device concatenation: on CUDA, concatenating the
        // uploaded mask with a device-computed dummy mask gave non-finite pooled rows for some buffer placements.
        // A dummy row has one present key (token 0); its pooled output is discarded.
        let tiled_rows = mention_count.div_ceil(MENTION_POOL_ROWS) * MENTION_POOL_ROWS;
        let mut mention_tile_tokens = mention_tokens.clone();
        mention_tile_tokens.resize(tiled_rows * span, 0);
        let mut mention_tile_missing = mention_token_missing.clone();
        for _ in mention_count..tiled_rows {
            mention_tile_missing.push(false);
            mention_tile_missing.extend(std::iter::repeat_n(true, span - 1));
        }
        let mention_source_missing=(mention_count>0).then(||source_union_missing(b,t,
            self.mentions.iter().map(|mention|(mention.row,mention.first,mention.last+1)),device));

        let entity_count = self.entities.len();
        debug_assert!(entity_count<=i32::MAX as usize,"entity indices must fit the uploaded integer type");
        let per_entity = self.entities.iter().map(|entity| entity.mentions.len()).max().unwrap_or(1);
        let mut entity_mentions = vec![0i32; entity_count * per_entity];
        let mut entity_mention_missing = vec![true; entity_count * per_entity];
        let mut entity_type = vec![0i32; entity_count];
        let mut entity_type_known = vec![0.0f32; entity_count];
        for (index, entity) in self.entities.iter().enumerate() {
            for (k, &mention) in entity.mentions.iter().enumerate() {
                debug_assert!(mention<mention_count,"entity mention gather is outside the mention bank");
                entity_mentions[index * per_entity + k] = mention as i32;
                entity_mention_missing[index * per_entity + k] = false;
            }
            if let Some(kind) = entity.entity_type {
                debug_assert!(kind<=i32::MAX as usize,"entity type index must fit the uploaded integer type");
                entity_type[index] = kind as i32;
                entity_type_known[index] = 1.0;
            }
        }

        SlotTensors {
            batch: b,
            slots_per_row: m,
            tokens: t,
            source_queries: self.source_queries,
            largest_entity_type: self.entities.iter().filter_map(|entity| entity.entity_type).max(),
            slot_valid: float(slot_valid, [b, m], device),
            slot_first: int(slot_first, [b, m], device),
            slot_last: int(slot_last, [b, m], device),
            pair_entities: int(pair_entities, [n, 2], device),
            subject_pointer: int(subject_pointer, [b, m], device),
            object_pointer: int(object_pointer, [b, m], device),
            distance_bucket: int(bucket, [n], device),
            direction: int(direction, [n], device),
            confidence: float(confidence, [n, 2], device),
            graph_offsets: int(graph_offsets, [n + 1], device),
            graph_edges: int(graph_edges, [edges], device),
            mention_tokens: int(mention_tokens, [mention_count * span], device),
            mention_token_missing: boolean(mention_token_missing, [mention_count, span], device),
            mention_boundaries: int(mention_boundaries, [mention_count, 2], device),
            mention_tile_tokens: int(mention_tile_tokens, [tiled_rows * span], device),
            mention_tile_missing: boolean(mention_tile_missing, [tiled_rows, span], device),
            mention_source_missing,
            entity_mentions: int(entity_mentions, [entity_count * per_entity], device),
            entity_mention_missing: boolean(entity_mention_missing, [entity_count, per_entity], device),
            entity_type: int(entity_type, [entity_count], device),
            entity_type_known: float(entity_type_known, [entity_count, 1], device),
        }
    }
}

/// Bucket of a token distance between two mentions (see [`DISTANCE_BUCKETS`]).
pub fn distance_bucket(distance: usize) -> usize {
    if distance <= 4 {
        distance
    } else {
        ((usize::BITS - distance.leading_zeros()) as usize + 2).min(DISTANCE_BUCKETS - 1)
    }
}

/// Mention pooling execution tile (rows), independent of document and entity boundaries.
pub(crate) const MENTION_POOL_ROWS: usize = 64;

/// Device index tensors of a [`SlotPlan`]. `N = B·M` flat slots, `N_m` mentions, `N_e` entities.
/// Flat token positions are `row · T + position`.
#[derive(Debug, Clone)]
pub struct SlotTensors {
    pub batch: usize,
    pub slots_per_row: usize,
    pub tokens: usize,
    /// Source-query plans use learned boundary fields; supplied-pair plans retain pooled entity inputs.
    pub source_queries: bool,
    /// Largest known entity type in the batch, checked against the pair encoder's type table.
    pub largest_entity_type: Option<usize>,
    /// `1` for real slots, `0` for padded slots, `[B, M]`.
    pub slot_valid: Tensor<2>,
    /// First and last token positions of the slot's document, `[B, M]`; padded slots span the whole row so
    /// their attention rows are never empty (their outputs are zeroed).
    pub slot_first: Tensor<2, Int>,
    pub slot_last: Tensor<2, Int>,
    /// Interleaved flat subject/object entity indices, `[N, 2]`; padding points at entity 0.
    /// Keeping both fields together enables a single entity-table gather per invocation.
    pub pair_entities: Tensor<2, Int>,
    /// Observed subject / object pointers as document entity indices, `[B, M]`, `-1` for padded slots.
    pub subject_pointer: Tensor<2, Int>,
    pub object_pointer: Tensor<2, Int>,
    /// Closest-mention distance bucket and direction, `[N]`.
    pub distance_bucket: Tensor<1, Int>,
    pub direction: Tensor<1, Int>,
    /// Subject and object entity confidence, `[N, 2]`.
    pub confidence: Tensor<2>,
    /// Exact symmetric entity-sharing adjacency, including self edges, in CSR form.
    /// Offsets `[N+1]`, flattened neighbor slot indices `[E]`; no maximum-degree padding.
    pub graph_offsets: Tensor<1, Int>,
    pub graph_edges: Tensor<1, Int>,
    /// Flat token positions of every mention, `[N_m · L]` (`L` = longest mention), and absent entries `[N_m, L]`.
    pub mention_tokens: Tensor<1, Int>,
    pub mention_token_missing: Tensor<2, Bool>,
    /// Interleaved flat first/last token positions for each mention, `[N_m, 2]`.
    pub mention_boundaries: Tensor<2, Int>,
    /// `mention_tokens` / `mention_token_missing` padded on the host to whole tiles of
    /// [`MENTION_POOL_ROWS`] rows, `[⌈N_m/64⌉·64 · L]` and `[⌈N_m/64⌉·64, L]`; dummy rows keep only token 0.
    pub mention_tile_tokens: Tensor<1, Int>,
    pub mention_tile_missing: Tensor<2, Bool>,
    /// Source positions unused by every mention, `[B,T,1]`; absent when there are no mentions.
    pub mention_source_missing:Option<Tensor<3,Bool>>,
    /// Mention indices of each entity `[N_e · K]` (`K` = most mentions of an entity) and absent entries `[N_e, K]`.
    pub entity_mentions: Tensor<1, Int>,
    pub entity_mention_missing: Tensor<2, Bool>,
    /// Known entity type (0 when unknown) `[N_e]` and `1`/`0` known flag `[N_e, 1]`.
    pub entity_type: Tensor<1, Int>,
    pub entity_type_known: Tensor<2>,
}

impl SlotTensors {
    /// Gathers both endpoint entity vectors in one operation, retaining subject/object order.
    pub fn gather_pair_entities(&self, entities: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let n = self.batch * self.slots_per_row;
        let h = entities.dims()[1];
        if n==0||entities.dims()[0]==0 {let zero=Tensor::zeros([n,h],&entities.device());return (zero.clone(),zero);}
        let endpoints = entities.select(0, self.pair_entities.clone().reshape([n * 2])).reshape([n, 2, h])
            .mask_fill(self.slot_valid.clone().lower_elem(0.5).reshape([n,1,1]).expand([n,2,h]),0.0);
        (
            endpoints.clone().slice([0..n, 0..1]).reshape([n, h]),
            endpoints.slice([0..n, 1..2]).reshape([n, h]),
        )
    }

    /// `true` at token positions outside each slot's document, `[B, M', T]` for slots `range` of the slot axis.
    pub fn outside_document(&self, range: std::ops::Range<usize>) -> Tensor<3, Bool> {
        document_key_mask(
            self.slot_first.clone().slice([0..self.batch, range.clone()]),
            self.slot_last.clone().slice([0..self.batch, range]),
            self.tokens,
        )
    }

    /// The same tensors without autodiff, for a pass that records no gradient.
    pub fn without_autodiff(&self) -> Self {
        Self {
            batch: self.batch,
            slots_per_row: self.slots_per_row,
            tokens: self.tokens,
            source_queries: self.source_queries,
            largest_entity_type: self.largest_entity_type,
            slot_valid: self.slot_valid.clone().inner(),
            slot_first: self.slot_first.clone().inner(),
            slot_last: self.slot_last.clone().inner(),
            pair_entities: self.pair_entities.clone().inner(),
            subject_pointer: self.subject_pointer.clone().inner(),
            object_pointer: self.object_pointer.clone().inner(),
            distance_bucket: self.distance_bucket.clone().inner(),
            direction: self.direction.clone().inner(),
            confidence: self.confidence.clone().inner(),
            graph_offsets: self.graph_offsets.clone().inner(),
            graph_edges: self.graph_edges.clone().inner(),
            mention_tokens: self.mention_tokens.clone().inner(),
            mention_token_missing: self.mention_token_missing.clone().inner(),
            mention_boundaries: self.mention_boundaries.clone().inner(),
            mention_tile_tokens: self.mention_tile_tokens.clone().inner(),
            mention_tile_missing: self.mention_tile_missing.clone().inner(),
            mention_source_missing:self.mention_source_missing.as_ref().map(|missing|missing.clone().inner()),
            entity_mentions: self.entity_mentions.clone().inner(),
            entity_mention_missing: self.entity_mention_missing.clone().inner(),
            entity_type: self.entity_type.clone().inner(),
            entity_type_known: self.entity_type_known.clone().inner(),
        }
    }
}

/// `true` where key position `t` lies outside `[first, last]` of each query, `[B, C, T]`.
pub fn document_key_mask(first: Tensor<2, Int>, last: Tensor<2, Int>, tokens: usize) -> Tensor<3, Bool> {
    let [b, c] = first.dims();
    let device = first.device();
    let positions = Tensor::<1, Int>::arange(0..tokens as i64, &device).reshape([1, 1, tokens]).expand([b, c, tokens]);
    let before = positions.clone().lower(first.unsqueeze_dim::<3>(2).expand([b, c, tokens]));
    let after = positions.greater(last.unsqueeze_dim::<3>(2).expand([b, c, tokens]));
    before.bool_or(after)
}

pub(crate) fn int<const D: usize>(values: Vec<i32>, shape: [usize; D], device: &Device) -> Tensor<D, Int> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

pub(crate) fn float<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

pub(crate) fn boolean<const D: usize>(values: Vec<bool>, shape: [usize; D], device: &Device) -> Tensor<D, Bool> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    // Frozen pre-merge implementation, used only for exact order comparison and
    // the opt-in host benchmark below.
    fn sorted_neighbor_reference(rows: &[Vec<Slot>], slots_per_row: usize) -> Vec<Vec<usize>> {
        let mut neighbors: Vec<Vec<usize>> = (0..rows.len() * slots_per_row).map(|flat| vec![flat]).collect();
        for (row, slots) in rows.iter().enumerate() {
            let mut by_entity: std::collections::HashMap<(usize, usize), Vec<usize>> = Default::default();
            for (m, slot) in slots.iter().enumerate() {
                for entity in [slot.subject, slot.object] {
                    if entity != usize::MAX { by_entity.entry((slot.document, entity)).or_default().push(m); }
                }
            }
            for (m, slot) in slots.iter().enumerate() {
                let list = &mut neighbors[row * slots_per_row + m];
                for entity in [slot.subject, slot.object] {
                    if let Some(sharing) = by_entity.get(&(slot.document, entity)) {
                        list.extend(sharing.iter().map(|&other| row * slots_per_row + other));
                    }
                }
                list.sort_unstable();
                list.dedup();
            }
        }
        neighbors
    }

    #[test]
    fn merged_graph_neighbors_preserve_sorted_order_documents_sentinels_and_padding() {
        let mut rows = vec![Vec::new(), Vec::new(), Vec::new()];
        for row in 0..2 {
            for document in 0..3 {
                for subject in [usize::MAX, 0, 1, 2] {
                    for object in [2, usize::MAX, 1, 0] {
                        rows[row].push(Slot { row, document, subject, object });
                    }
                }
            }
            rows[row].rotate_left(row * 7);
        }
        for padding in [48, 64] {
            assert_eq!(SlotPlan::neighbor_lists(&rows, padding), sorted_neighbor_reference(&rows, padding));
        }
        assert!(SlotPlan::neighbor_lists(&[], 0).is_empty());
    }

    #[test]
    #[ignore = "CPU timing diagnostic; run optimized with --nocapture"]
    fn graph_neighbor_host_before_after_timing() {
        use std::hint::black_box;
        use std::time::Instant;
        for entities in [16, 32, 64] {
            let rows = (0..4).map(|row| (0..entities).flat_map(|subject| (0..entities)
                .filter(move |&object| object != subject)
                .map(move |object| Slot { row, document: 0, subject, object })).collect::<Vec<_>>()).collect::<Vec<_>>();
            let width = pair_axis_bucket(rows[0].len());
            assert_eq!(SlotPlan::neighbor_lists(&rows, width), sorted_neighbor_reference(&rows, width));
            let repeats = 12;
            // Alternate arms so neither arm always receives a colder allocator.
            let mut before = std::time::Duration::ZERO;
            let mut after = std::time::Duration::ZERO;
            for repeat in 0..repeats {
                for candidate in [repeat % 2 == 0, repeat % 2 != 0] {
                    let start = Instant::now();
                    let output = if candidate { SlotPlan::neighbor_lists(black_box(&rows), width) }
                        else { sorted_neighbor_reference(black_box(&rows), width) };
                    black_box(output);
                    if candidate { after += start.elapsed(); } else { before += start.elapsed(); }
                }
            }
            println!("graph_neighbor_host entities={entities} rows=4 slots_per_row={width} repeats={repeats} before_ms={:.6} after_ms={:.6} speedup={:.3}",
                before.as_secs_f64()*1000.0/repeats as f64, after.as_secs_f64()*1000.0/repeats as f64,
                before.as_secs_f64()/after.as_secs_f64());
        }
        // Actual pair-plan entity counts from the warm fbfa update9480 trace:
        // 23 groups, preserving each group's physical rows and document splits.
        let shapes: Vec<Vec<Vec<usize>>> = serde_json::from_str(
            "[[[21],[20]],[[32]],[[32]],[[16],[15]],[[32]],[[32]],[[15]],[[11,13]],[[32]],[[13],[9,13]],[[32]],[[13],[12]],[[32],[32]],[[32]],[[32,32]],[[32]],[[32]],[[32,32]],[[32]],[[32,32],[32,32]],[[8]],[[12,2]],[[32]]]").unwrap();
        let fixtures=shapes.iter().map(|group| {
            let rows=group.iter().enumerate().map(|(row,documents)| documents.iter().enumerate()
                .flat_map(|(document,&entities)| (0..entities).flat_map(move |subject| (0..entities)
                    .filter(move |&object| object!=subject)
                    .map(move |object| Slot {row,document,subject,object}))).collect::<Vec<_>>()).collect::<Vec<_>>();
            let width=pair_axis_bucket(rows.iter().map(Vec::len).max().unwrap());
            assert_eq!(SlotPlan::neighbor_lists(&rows,width),sorted_neighbor_reference(&rows,width));
            (rows,width)
        }).collect::<Vec<_>>();
        let repeats=12;
        let mut before=std::time::Duration::ZERO;
        let mut after=std::time::Duration::ZERO;
        for repeat in 0..repeats {
            for candidate in [repeat%2==0,repeat%2!=0] {
                let start=Instant::now();
                for (rows,width) in &fixtures {
                    black_box(if candidate {SlotPlan::neighbor_lists(black_box(rows),*width)}
                        else {sorted_neighbor_reference(black_box(rows),*width)});
                }
                if candidate {after+=start.elapsed();}else{before+=start.elapsed();}
            }
        }
        println!("graph_neighbor_host warm_fbfa_update9480 groups={} repeats={repeats} before_ms={:.6} after_ms={:.6} saved_ms={:.6} speedup={:.3}",
            fixtures.len(),before.as_secs_f64()*1000.0/repeats as f64,after.as_secs_f64()*1000.0/repeats as f64,
            (before.as_secs_f64()-after.as_secs_f64())*1000.0/repeats as f64,before.as_secs_f64()/after.as_secs_f64());
    }

    #[test]
    fn exp004_decoded_self_pairs_are_valid_features_without_changing_supplied_pair_policy(){
        let layout=DocumentLayout::one_document_per_row(&[2],2);
        let documents=vec![vec![DocumentEntities{entities:vec![Entity::provided(vec![TokenSpan::new(0,1)])]}]];
        let pairs=vec![vec![vec![(0,0)]]];
        assert!(matches!(SlotPlan::new(&layout,&documents,&Candidates::Supplied(pairs.clone())),Err(PlanError::CandidateSamePair{..})));
        let resolved=SlotPlan::new_resolved(&layout,&documents,pairs).unwrap();
        assert_eq!(resolved.slot_count(),1);
        assert_eq!((resolved.rows()[0][0].subject,resolved.rows()[0][0].object),(0,0));
        assert!(matches!(SlotPlan::new_resolved(&layout,&documents,vec![vec![vec![(0,0),(0,0)]]]),Err(PlanError::CandidateRepeated{..})));
    }

    fn entity(spans: &[(usize, usize)]) -> Entity {
        Entity::provided(spans.iter().map(|&(start, end)| TokenSpan::new(start, end)).collect())
    }

    #[test]
    fn exp004_source_query_upload_keeps_sentinels_out_of_entity_gathers_with_padded_rows_cpu() {
        let device=Device::ndarray();
        let layout=DocumentLayout::packed(vec![vec![3],vec![],vec![2,2],vec![]],8).with_document_padding(8);
        let plan=SlotPlan::queries(&layout,&[vec![2],vec![],vec![1,2],vec![]]).unwrap().with_slot_padding(8);
        let slots=plan.tensors(&device);
        assert!(plan.rows().iter().flatten().all(|slot|slot.subject==usize::MAX&&slot.object==usize::MAX));
        for pointers in [&slots.subject_pointer,&slots.object_pointer] {
            assert!(pointers.to_data().try_to_vec_as::<i32>().unwrap().iter().all(|&index|index==-1));
        }
        assert!(slots.pair_entities.to_data().try_to_vec_as::<i32>().unwrap().iter().all(|&index|index==0));
        assert!(slots.graph_edges.to_data().try_to_vec_as::<i32>().unwrap().iter().all(|&index|(0..32).contains(&index)));
        for (row,queries) in plan.rows().iter().enumerate() {
            for (query,owner) in queries.iter().enumerate() {
                assert!(plan.neighbors(row*8+query).iter().all(|&neighbor|
                    neighbor/8==row&&plan.rows()[row][neighbor%8].document==owner.document));
            }
        }
        let (subject,object)=slots.gather_pair_entities(Tensor::zeros([0,4],&device));
        for endpoint in [subject,object] {
            assert_eq!(endpoint.dims(),[32,4]);
            assert!(endpoint.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==0.0));
        }
    }

    #[test]
    fn plan_rejects_invalid_input_and_lists_neighbors() {
        let layout = DocumentLayout::packed(vec![vec![6, 4]], 12);
        let documents = vec![vec![
            DocumentEntities { entities: vec![entity(&[(0, 1)]), entity(&[(2, 3), (4, 6)]), entity(&[(5, 6)])] },
            DocumentEntities { entities: vec![entity(&[(0, 2)]), entity(&[(3, 4)])] },
        ]];
        let plan = SlotPlan::new(&layout, &documents, &Candidates::AllOrderedPairs).unwrap();
        assert_eq!(plan.slots_per_row(), 6 + 2);
        assert_eq!(plan.document_range(0, 1), (6, 9));
        // Slot (0, 1) of document 0 shares an entity with every document-0 slot except (2, ?) pairs without 0 or 1.
        let first = plan.rows()[0].iter().position(|s| s.document == 0 && s.subject == 0 && s.object == 1).unwrap();
        let neighbors: Vec<Slot> = plan.neighbors(first).iter().map(|&flat| plan.rows()[0][flat]).collect();
        assert_eq!(neighbors.len(), 6);
        assert!(neighbors.iter().all(|s| s.document == 0));
        assert_eq!(plan.max_degree(), 5);

        let outside = vec![vec![
            DocumentEntities { entities: vec![entity(&[(5, 7)])] },
            DocumentEntities::default(),
        ]];
        assert!(matches!(
            SlotPlan::new(&layout, &outside, &Candidates::AllOrderedPairs),
            Err(PlanError::MentionOutsideDocument { .. })
        ));
        let repeated = Candidates::Supplied(vec![vec![vec![(0, 1), (0, 1)], vec![]]]);
        assert!(matches!(SlotPlan::new(&layout, &documents, &repeated), Err(PlanError::CandidateRepeated { .. })));
        let same = Candidates::Supplied(vec![vec![vec![(2, 2)], vec![]]]);
        assert!(matches!(SlotPlan::new(&layout, &documents, &same), Err(PlanError::CandidateSamePair { .. })));
        let supplied = Candidates::Supplied(vec![vec![vec![(2, 0)], vec![(1, 0)]]]);
        let plan = SlotPlan::new(&layout, &documents, &supplied).unwrap();
        assert_eq!(plan.rows()[0], [Slot { row: 0, document: 0, subject: 2, object: 0 }, Slot { row: 0, document: 1, subject: 1, object: 0 }]);
    }
}
