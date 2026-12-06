//! Learned same-entity linking of decoded or provided mentions (EXP-004 amendment, 2026-10-19).
//!
//! Every unordered pair of mentions inside one document of the physical batch is scored by one learned head:
//!
//! ```text
//! Simplification R20 (design choice): each mention is compressed to its start, end, and mean
//! interior representation (zero for one/two-token mentions), losing interior token order.
//! a_m   = [h_start ; h_end ; mean_{start < t < end−1} h_t]            interior mean (0 for 1–2 token mentions)
//! x_ij  = [a_i + a_j ; |a_i − a_j| ; a_i ⊙ a_j ; g_ij ; p_i + p_j ; |p_i − p_j| ; p_i ⊙ p_j]
//! ℓ_ij  = W_o · MLP(x_ij),   links of a document = the expected-F1 set of the pairs' sigmoid(ℓ_ij)
//! ```
//!
//! `g_ij` contains exact and folded text match, trigram Jaccard, acronym match, token gap, token and
//! byte overlap, the shared single-token flag, and folded alphanumeric text and set comparisons.
//! Unicode normalization is unary host metadata. Pair comparisons and sorted-set intersections run
//! on the GPU and are symmetric under swapping the mentions.
//! Simplification R21 (design choice): these lexical and overlap features are inputs to the learned linker.
//! Only requested pairs are scored in fixed tiles of `pair_chunk` pairs.
//!
//! Predicted links are grouped into entities as connected components; each entity keeps the original byte spans
//! of its mentions, so no source offset is changed.

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::TensorData;

use crate::learned_output::{
    KnownBinaryTargets, LEARNED_OUTPUT_CHUNK, LEARNED_OUTPUT_WIDTH, LearnedOutputMlp, binary_bce, binary_output_logits,
    connected_components, symmetric_features,
};
use crate::plan::{DISTANCE_BUCKETS, distance_bucket};
#[path = "same_entity_features.rs"]
mod text_features;

/// Lexical and overlap features alongside the one-hot token gap.
pub const LINK_HOST_FEATURES: usize = LEGACY_LINK_FEATURES + 6;
const LEGACY_LINK_FEATURES: usize = 4 + DISTANCE_BUCKETS;
const EXACT: usize = 0;
const CASEFOLD: usize = 1;
const JACCARD: usize = 2;
const ACRONYM: usize = 3;
const GAP: usize = 4;
const TOKEN_OVERLAP: usize = LEGACY_LINK_FEATURES;
const BYTE_OVERLAP: usize = TOKEN_OVERLAP + 1;
const SAME_TOKEN: usize = BYTE_OVERLAP + 1;
const COMPACT_MATCH: usize = SAME_TOKEN + 1;
const WORD_OVERLAP: usize = COMPACT_MATCH + 1;
const CHARACTER_OVERLAP: usize = WORD_OVERLAP + 1;

/// One mention of the physical batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkMention {
    /// Physical batch row and document index inside the row.
    pub row: usize,
    pub document: usize,
    /// Row token positions, half-open `[token_start, token_end)`.
    pub token_start: usize,
    pub token_end: usize,
    /// Original source byte span, half-open; carried unchanged into the linked entities.
    pub byte_start: usize,
    pub byte_end: usize,
    /// The source substring of the mention.
    pub text: String,
}

impl LinkMention {
    /// Source-overlap features, independent of the pointer representation of a raw boundary.
    /// Nonempty covers must overlap `[start,end)` strictly: a preceding token's end edge
    /// is not mention content. Empty byte-fallback covers at `start <= byte < end`
    /// belong to the character's token sequence, matching `raw_covers_to_tokens`.
    /// `first_token` locates this document's covers in its packed encoder row.
    pub fn from_raw_span(row:usize,document:usize,first_token:usize,text:&str,
        covers:impl Iterator<Item=(usize,usize)>,span:(usize,usize))->Option<Self>{
        let surface=text.get(span.0..span.1)?;
        let tokens=crate::plan::raw_covers_to_tokens(covers,span.0,span.1)?;
        Some(Self{row,document,token_start:first_token+tokens.start,token_end:first_token+tokens.end,
            byte_start:span.0,byte_end:span.1,text:surface.to_owned()})
    }
}

/// Invalid mention or pair input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkError {
    EmptyTokenSpan { mention: usize },
    EmptyByteSpan { mention: usize },
    PairMentionMissing { pair: (usize, usize), mentions: usize },
    PairSameMention { mention: usize },
    PairAcrossDocuments { pair: (usize, usize) },
    PairRepeated { pair: (usize, usize) },
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTokenSpan { mention } => write!(f, "mention {mention} has an empty token span"),
            Self::EmptyByteSpan { mention } => write!(f, "mention {mention} has an empty byte span"),
            Self::PairMentionMissing { pair, mentions } => {
                write!(f, "pair {pair:?} names a mention outside 0..{mentions}")
            }
            Self::PairSameMention { mention } => write!(f, "pair links mention {mention} with itself"),
            Self::PairAcrossDocuments { pair } => write!(f, "pair {pair:?} joins mentions of different documents"),
            Self::PairRepeated { pair } => write!(f, "pair {pair:?} appears more than once"),
        }
    }
}

impl std::error::Error for LinkError {}

/// Host text features of one mention, computed once per batch and reused by every pair.
#[derive(Debug, Clone)]
struct MentionText {
    folded: String,
    /// Sorted distinct character 3-grams of `folded`; empty when `folded` has fewer than 3 characters, in which
    /// case the whole folded text is the only item and matches only an equal folded text.
    grams: Vec<[char; 3]>,
    /// Folded alphanumeric characters, when the text is a single word that can be an acronym.
    short_form: Option<String>,
    /// Folded initials of all words and of the words starting with an uppercase letter or digit (≥ 2 words).
    initials: Option<(String, String)>,
    /// Full case-folded text with only alphanumeric characters retained.
    compact: String,
    /// Distinct folded alphanumeric word runs and characters.
    words: Vec<String>,
    characters: Vec<char>,
}

impl MentionText {
    fn new(text: &str) -> Self {
        let folded = caseless::default_case_fold_str(text);
        let characters: Vec<char> = folded.chars().collect();
        let mut grams: Vec<[char; 3]> = characters.windows(3).map(|gram| [gram[0], gram[1], gram[2]]).collect();
        grams.sort_unstable();
        grams.dedup();
        let words: Vec<&str> =
            text.split(|c: char| c.is_whitespace() || c == '-').filter(|word| !word.is_empty()).collect();
        let compact: String = characters.iter().copied().filter(|c| c.is_alphanumeric()).collect();
        let short_form = (words.len() == 1)
            .then(|| compact.clone())
            .filter(|compact| compact.chars().count() >= 2);
        let initials = (words.len() >= 2).then(|| {
            let first = |word: &&str| word.chars().next().filter(|c| c.is_alphanumeric());
            let all: String = words.iter().filter_map(first).collect();
            let capitalized: String =
                words.iter().filter_map(first).filter(|c| c.is_uppercase() || c.is_numeric()).collect();
            (caseless::default_case_fold_str(&all), caseless::default_case_fold_str(&capitalized))
        });
        let mut words = folded.split(|c: char| !c.is_alphanumeric())
            .filter(|word| !word.is_empty()).map(str::to_owned).collect::<Vec<_>>();
        words.sort_unstable();
        words.dedup();
        let mut characters = compact.chars().collect::<Vec<_>>();
        characters.sort_unstable();
        characters.dedup();
        Self { folded, grams, short_form, initials, compact, words, characters }
    }

    #[cfg(any(test, feature = "cpu-oracle"))]
    fn abbreviates(&self, other: &Self) -> bool {
        match (&self.short_form, &other.initials) {
            (Some(short), Some((all, capitalized))) => {
                short == all || (capitalized.chars().count() >= 2 && short == capitalized)
            }
            _ => false,
        }
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
fn set_jaccard<T: Ord>(a:&[T],b:&[T],empty:f32)->f32{
    if a.is_empty() && b.is_empty() {return empty;}
    let (mut i,mut j,mut shared)=(0,0,0);
    while i<a.len() && j<b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less=>i+=1,
            std::cmp::Ordering::Greater=>j+=1,
            std::cmp::Ordering::Equal=>{shared+=1;i+=1;j+=1;}
        }
    }
    shared as f32/(a.len()+b.len()-shared) as f32
}

#[cfg(any(test, feature = "cpu-oracle"))]
fn interval_iou(a:(usize,usize),b:(usize,usize))->f32{
    let intersection=a.1.min(b.1).saturating_sub(a.0.max(b.0));
    if intersection==0 {return 0.0;}
    intersection as f32/(a.1.max(b.1)-a.0.min(b.0)) as f32
}

/// The symmetric host features `g_ij` of two mentions.
#[cfg(any(test, feature = "cpu-oracle"))]
fn pair_host_features(a: &LinkMention, b: &LinkMention, text_a: &MentionText, text_b: &MentionText) -> [f32; LINK_HOST_FEATURES] {
    let mut features = [0.0f32; LINK_HOST_FEATURES];
    let flag=|yes|f32::from(u8::from(yes));
    features[EXACT] = flag(a.text == b.text);
    features[CASEFOLD] = flag(text_a.folded == text_b.folded);
    // Texts shorter than three characters preserve the whole-text comparison.
    features[JACCARD] = set_jaccard(&text_a.grams,&text_b.grams,features[CASEFOLD]);
    features[ACRONYM] = flag(text_a.abbreviates(text_b) || text_b.abbreviates(text_a));
    let gap = a.token_start.max(b.token_start).saturating_sub(a.token_end.min(b.token_end));
    features[GAP + distance_bucket(gap)] = 1.0;
    features[TOKEN_OVERLAP]=interval_iou((a.token_start,a.token_end),(b.token_start,b.token_end));
    features[BYTE_OVERLAP]=interval_iou((a.byte_start,a.byte_end),(b.byte_start,b.byte_end));
    features[SAME_TOKEN]=flag(a.token_start==b.token_start && a.token_end==b.token_end && a.token_end-a.token_start==1);
    features[COMPACT_MATCH]=flag(!text_a.compact.is_empty() && text_a.compact==text_b.compact);
    features[WORD_OVERLAP]=set_jaccard(&text_a.words,&text_b.words,0.0);
    features[CHARACTER_OVERLAP]=set_jaccard(&text_a.characters,&text_b.characters,0.0);
    features
}

/// Validated mentions and requested within-document pairs; no quadratic text-feature bank.
#[derive(Debug, Clone)]
pub struct LinkBatch {
    mentions: Vec<LinkMention>,
    /// `(first, second)` mention indices, `first < second`, same row and document.
    pairs: Vec<(usize, usize)>,
}

impl LinkBatch {
    /// Every unordered pair of distinct mentions sharing a row and document: documents in `(row, document)` order,
    /// and inside a document `(first, second)` in mention index order.
    pub fn within_documents(mentions: Vec<LinkMention>) -> Result<Self, LinkError> {
        let mut documents: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (index, mention) in mentions.iter().enumerate() {
            documents.entry((mention.row, mention.document)).or_default().push(index);
        }
        let total = documents.values().map(|members| members.len() * members.len().saturating_sub(1) / 2).sum();
        let mut pairs = Vec::with_capacity(total);
        for members in documents.values() {
            for (k, &first) in members.iter().enumerate() {
                pairs.extend(members[k + 1..].iter().map(|&second| (first, second)));
            }
        }
        Self::with_pairs(mentions, pairs)
    }

    /// A given pair list; each pair is stored as `(smaller, larger)` mention index.
    pub fn with_pairs(mentions: Vec<LinkMention>, pairs: Vec<(usize, usize)>) -> Result<Self, LinkError> {
        for (index, mention) in mentions.iter().enumerate() {
            if mention.token_end <= mention.token_start {
                return Err(LinkError::EmptyTokenSpan { mention: index });
            }
            if mention.byte_end <= mention.byte_start {
                return Err(LinkError::EmptyByteSpan { mention: index });
            }
        }
        let mut seen = HashSet::with_capacity(pairs.len());
        let mut ordered = Vec::with_capacity(pairs.len());
        for (a, b) in pairs {
            if a >= mentions.len() || b >= mentions.len() {
                return Err(LinkError::PairMentionMissing { pair: (a, b), mentions: mentions.len() });
            }
            if a == b {
                return Err(LinkError::PairSameMention { mention: a });
            }
            let pair = (a.min(b), a.max(b));
            if mentions[a].row != mentions[b].row || mentions[a].document != mentions[b].document {
                return Err(LinkError::PairAcrossDocuments { pair });
            }
            if !seen.insert(pair) {
                return Err(LinkError::PairRepeated { pair });
            }
            ordered.push(pair);
        }
        Ok(Self { mentions, pairs: ordered })
    }

    /// The pairs at `keep` (indices into [`LinkBatch::pairs`]); all mentions are kept.
    pub fn select(&self, keep: &[usize]) -> Self {
        Self { mentions: self.mentions.clone(), pairs: keep.iter().map(|&index|self.pairs[index]).collect() }
    }

    pub fn mentions(&self) -> &[LinkMention] {
        &self.mentions
    }

    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    /// Scalar lexical oracle, never used by model execution.
    #[cfg(any(test, feature = "cpu-oracle"))]
    pub fn host_features(&self, index: usize) -> [f32; LINK_HOST_FEATURES] {
        let (a,b)=self.pairs[index];
        text_features::oracle(&self.mentions[a],&self.mentions[b])
    }
}

#[derive(Config, Debug)]
pub struct SameEntityLinkerConfig {
    /// Width `h` of the packed token features given to the forward pass.
    #[config(default = 512)]
    pub source_hidden: usize,
    /// Number of entity types of the optional type-probability input; 0 disables it.
    #[config(default = 0)]
    pub entity_types: usize,
    /// Pairs per execution tile of the flat pair list.
    #[config(default = "LEARNED_OUTPUT_CHUNK")]
    pub pair_chunk: usize,
}

impl SameEntityLinkerConfig {
    /// Width of the MLP input `x_ij`.
    pub fn input_width(&self) -> usize {
        9 * self.source_hidden + LINK_HOST_FEATURES + 3 * self.entity_types
    }

    pub fn init(&self, device: &Device) -> SameEntityLinker {
        assert!(self.pair_chunk > 0, "pair_chunk must be positive");
        SameEntityLinker {
            mlp: LearnedOutputMlp::new(self.input_width(), device),
            output: LinearConfig::new(LEARNED_OUTPUT_WIDTH, 1).init(device),
            source_hidden: self.source_hidden,
            entity_types: self.entity_types,
            pair_chunk: self.pair_chunk,
        }
    }
}

#[derive(Module, Debug)]
pub struct SameEntityLinker {
    pub mlp: LearnedOutputMlp,
    /// `W_o: [512, 1]`.
    pub output: Linear,
    source_hidden: usize,
    entity_types: usize,
    pair_chunk: usize,
}

/// Same-entity target of a mention pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkTarget {
    Same,
    Different,
    /// At least one mention has no unambiguous gold identity: no loss.
    Unknown,
}

/// Targets of every pair from per-mention gold entity identities (`None` = unmatched or ambiguous).
pub fn link_targets(batch: &LinkBatch, identities: &[Option<usize>]) -> Vec<LinkTarget> {
    assert_eq!(identities.len(), batch.mentions.len(), "one identity per mention");
    batch
        .pairs
        .iter()
        .map(|&(a, b)| match (identities[a], identities[b]) {
            (Some(x), Some(y)) if x == y => LinkTarget::Same,
            (Some(_), Some(_)) => LinkTarget::Different,
            _ => LinkTarget::Unknown,
        })
        .collect()
}

/// Loss of one training step of the linker.
#[derive(Debug, Clone)]
pub struct LinkLoss {
    /// Mean binary cross-entropy over known pairs; a constant 0 when no pair is known.
    pub loss: Tensor<1>,
    pub known_pairs: usize,
    pub positive_pairs: usize,
}

/// Reusable GPU unary mention vectors and exact lexical metadata. Pair logits
/// remain local to the caller's requested graph, never global transitive groups.
#[derive(Debug, Clone)]
pub struct PreparedLinkMentions {
    vectors: Tensor<2>,
    text: text_features::PreparedText,
    types: Option<Tensor<2>>,
}

impl SameEntityLinker {
    pub fn set_precision(&mut self,precision:dre_core::Precision) {self.mlp.set_precision(precision);}
    /// Link logits `[P]` of every pair of `batch`. `source: [B, T, h]`; `type_probabilities: [N_mentions, types]`
    /// is required exactly when the linker was built with entity types. An empty pair list gives `[0]`.
    pub fn forward(&self, source: Tensor<3>, batch: &LinkBatch, type_probabilities: Option<Tensor<2>>) -> Tensor<1> {
        let all: Vec<usize> = (0..batch.pair_count()).collect();
        self.score(source, batch, &all, type_probabilities)
    }

    /// Logits of the pairs `selection` (indices into [`LinkBatch::pairs`]), in that order. Only the mentions of
    /// the selected pairs are pooled.
    fn score(&self, source: Tensor<3>, batch: &LinkBatch, selection: &[usize], type_probabilities: Option<Tensor<2>>) -> Tensor<1> {
        let [rows, tokens, hidden] = source.dims();
        assert_eq!(hidden, self.source_hidden, "source feature width");
        assert_eq!(
            type_probabilities.is_some(),
            self.entity_types > 0,
            "type probabilities are given exactly when the linker has entity types"
        );
        if let Some(types) = &type_probabilities {
            assert_eq!(types.dims(), [batch.mentions.len(), self.entity_types], "type probability shape");
        }
        let device = source.device();
        if selection.is_empty() {
            return Tensor::zeros([0], &device);
        }
        debug_assert!(batch.mentions.len()<=i32::MAX as usize,"mention rows exceed index representation");
        debug_assert!(selection.iter().all(|&pair|pair<batch.pair_count()),"selected pair outside batch pair rows");
        for (index, mention) in batch.mentions.iter().enumerate() {
            assert!(
                mention.row < rows && mention.token_end <= tokens,
                "mention {index} lies outside the [{rows}, {tokens}] source"
            );
        }

        // Compact rows of the mentions the selected pairs use.
        let mut compact = vec![usize::MAX; batch.mentions.len()];
        let mut used = Vec::new();
        for &pair in selection {
            let (a, b) = batch.pairs[pair];
            debug_assert!(a<compact.len()&&b<compact.len(),"pair endpoint outside mention rows");
            for mention in [a, b] {
                if compact[mention] == usize::MAX {
                    compact[mention] = used.len();
                    used.push(mention);
                }
            }
        }
        let text=text_features::PreparedText::new(used.iter().map(|&i|&batch.mentions[i]),&device);
        let types=type_probabilities.map(|types|types.select(0,crate::plan::int(used.iter().map(|&m|m as i32).collect(),[used.len()],&device)));
        let vectors=self.mention_vectors(source,&batch.mentions,&used);
        let prepared=PreparedLinkMentions{vectors,text,types};
        let pairs=selection.iter().map(|&pair|{let (a,b)=batch.pairs[pair];(compact[a],compact[b])}).collect::<Vec<_>>();
        self.score_prepared(&prepared,&pairs)
    }

    /// Pool each inventory mention once. Inference reuses this across exact
    /// assignment trials; training supplies only known-pair endpoints.
    pub fn prepare_mentions(&self,source:Tensor<3>,mentions:&[LinkMention],types:Option<Tensor<2>>)->PreparedLinkMentions {
        let [rows,tokens,hidden]=source.dims();assert_eq!(hidden,self.source_hidden);
        assert_eq!(types.is_some(),self.entity_types>0);
        if let Some(types)=&types {assert_eq!(types.dims(),[mentions.len(),self.entity_types]);}
        assert!(mentions.iter().all(|m|m.row<rows&&m.token_start<m.token_end&&m.token_end<=tokens));
        let text=text_features::PreparedText::new(mentions.iter(),&source.device());
        let vectors=self.mention_vectors(source,mentions,&(0..mentions.len()).collect::<Vec<_>>());
        PreparedLinkMentions {vectors,text,types}
    }

    /// Score precisely these missing pairs using reusable unary data.
    pub fn score_prepared(&self,prepared:&PreparedLinkMentions,pairs:&[(usize,usize)])->Tensor<1> {
        let device=prepared.vectors.device();
        if pairs.is_empty(){return Tensor::zeros([0],&device);}
        let count=prepared.vectors.dims()[0];
        assert!(pairs.iter().all(|&(a,b)|a<count&&b<count&&a!=b));
        let mut logits=Vec::with_capacity(pairs.len().div_ceil(self.pair_chunk));
        for tile in pairs.chunks(self.pair_chunk) {
            let index=|right:bool|crate::plan::int(tile.iter().map(|&(a,b)|if right{b as i32}else{a as i32}).collect(),[tile.len()],&device);
            let first=index(false);let second=index(true);
            let lexical=prepared.text.features(first.clone(),second.clone());
            let mut input=vec![symmetric_features(prepared.vectors.clone().select(0,first.clone()),
                prepared.vectors.clone().select(0,second.clone())),lexical];
            if let Some(types)=&prepared.types {
                input.push(symmetric_features(types.clone().select(0,first),types.clone().select(0,second)));
            }
            logits.push(binary_output_logits(&self.mlp,&self.output,Tensor::cat(input,1)));
        }
        if logits.len()==1{logits.pop().unwrap()}else{Tensor::cat(logits,0)}
    }

    /// `a_m = [h_start; h_end; interior mean]` for the mentions `used`, `[used, 3h]`. The interior is the span without
    /// its first and last token, `[start + 1, end − 1)`; its mean is `(prefix[end − 1] − prefix[start + 1]) / (width − 2)`
    /// from a document-local prefix sum, and exactly 0 for mentions of 1 or 2 tokens.
    /// If every used interior is empty, no mask or prefix is needed. Otherwise tokens outside the used interiors
    /// are selected to zero before the sum, so unrelated nonfinite source positions cannot contaminate a valid
    /// mention. Prefixes restart per document to avoid cancellation from another document's large values.
    /// Memory is `O(B·T·h + used·h)` whatever the span lengths.
    fn mention_vectors(&self, source: Tensor<3>, all: &[LinkMention], used: &[usize]) -> Tensor<2> {
        let [rows, tokens, hidden] = source.dims();
        let device = source.device();
        let count = used.len();
        debug_assert!(rows.checked_mul(tokens).is_some_and(|size|size<=i32::MAX as usize),
            "source rows exceed index representation");
        debug_assert!(tokens.checked_add(1).and_then(|width|rows.checked_mul(width)).is_some_and(|size|size<=i32::MAX as usize),
            "prefix rows exceed index representation");
        debug_assert!(used.iter().all(|&mention|mention<all.len()),"used mention outside host mention rows");
        let mut starts = Vec::with_capacity(count);
        let mut ends = Vec::with_capacity(count);
        let mut upper = Vec::with_capacity(count);
        let mut lower = Vec::with_capacity(count);
        let mut widths = Vec::with_capacity(count);
        let mut interiors = Vec::with_capacity(count);
        let mut documents = BTreeMap::<(usize, usize), (usize, usize, usize)>::new();
        for m in used.iter().map(|&m| &all[m]) {
            debug_assert!(m.row<rows&&m.token_start<m.token_end&&m.token_end<=tokens,"mention source interval outside physical source");
            starts.push((m.row * tokens + m.token_start) as i32);
            ends.push((m.row * tokens + m.token_end - 1) as i32);
            let interior_start = m.token_start + 1;
            let interior_end = (m.token_end - 1).max(interior_start);
            widths.push((interior_end - interior_start).max(1) as f32);
            if interior_start < interior_end {
                interiors.push((m.row, interior_start, interior_end));
                documents.entry((m.row, m.document)).and_modify(|range| {
                    range.0 = range.0.min(interior_start);
                    range.1 = range.1.max(interior_end);
                }).or_insert((interior_start, interior_end, 0));
            }
        }
        let int = |values: Vec<i32>, axis_rows: usize| {
            debug_assert_eq!(values.len(),count,"mention selector row count");
            debug_assert!(values.iter().all(|&index|index>=0&&(index as usize)<axis_rows),"mention source selector outside target rows");
            Tensor::<1, Int>::from_data(TensorData::new(values, [count]), &device)
        };
        let interior = if interiors.is_empty() {
            // The original all-zero masked prefix subtracts identical +0 values and has zero source adjoint.
            Tensor::zeros([count, hidden], &device)
        } else {
            let outside = crate::plan::source_union_missing(rows, tokens, interiors, &device);
            let clean = source.clone().mask_fill(outside, 0.0);
            let mut pieces = Vec::with_capacity(2 * documents.len());
            let mut prefix_rows = 0;
            for (&(row, _), range) in &mut documents {
                range.2 = prefix_rows;
                pieces.push(Tensor::zeros([1, hidden], &device));
                pieces.push(clean.clone().slice([row..row + 1, range.0..range.1])
                    .cumsum(1).reshape([range.1 - range.0, hidden]));
                prefix_rows += range.1 - range.0 + 1;
            }
            for m in used.iter().map(|&m| &all[m]) {
                if m.token_end - m.token_start > 2 {
                    let &(first, _, base) = &documents[&(m.row, m.document)];
                    lower.push((base + m.token_start + 1 - first) as i32);
                    upper.push((base + m.token_end - 1 - first) as i32);
                } else {
                    lower.push(0);
                    upper.push(0);
                }
            }
            let prefix = Tensor::cat(pieces, 0);
            let widths = Tensor::<2>::from_data(TensorData::new(widths, [count, 1]), &device);
            (prefix.clone().select(0, int(upper, prefix_rows))
                - prefix.select(0, int(lower, prefix_rows))) / widths
        };
        let flat = source.reshape([rows * tokens, hidden]);
        let start = flat.clone().select(0, int(starts,rows*tokens));
        let end = flat.select(0, int(ends,rows*tokens));
        Tensor::cat(vec![start, end, interior], 1)
    }

    /// Training loss over the known pairs of `batch`. Unknown pairs are removed before the head runs.
    pub fn training_loss(
        &self,
        source: Tensor<3>,
        batch: &LinkBatch,
        type_probabilities: Option<Tensor<2>>,
        targets: &[LinkTarget],
    ) -> LinkLoss {
        assert_eq!(targets.len(), batch.pair_count(), "one target per pair");
        let known: Vec<usize> = (0..targets.len()).filter(|&index| targets[index] != LinkTarget::Unknown).collect();
        let labels: Vec<f32> = known.iter().map(|&index| f32::from(u8::from(targets[index] == LinkTarget::Same))).collect();
        let positive_pairs = labels.iter().filter(|&&label| label > 0.0).count();
        if known.is_empty() {
            return LinkLoss { loss: Tensor::zeros([1], &source.device()), known_pairs: 0, positive_pairs: 0 };
        }
        let logits = self.score(source, batch, &known, type_probabilities);
        let weights = vec![1.0; labels.len()];
        LinkLoss { loss: binary_bce(logits, &KnownBinaryTargets { labels, weights }), known_pairs: known.len(), positive_pairs }
    }

    /// Batched per-document mean BCE `[documents]`, running `self.score` once across all documents
    /// instead of one forward/backward per document. Documents with zero known pairs receive `0.0`.
    pub fn training_losses_per_document(
        &self,
        source: Tensor<3>,
        batch: &LinkBatch,
        type_probabilities: Option<Tensor<2>>,
        targets: &[LinkTarget],
        pair_document: &[usize],
        documents: usize,
    ) -> Tensor<1> {
        assert_eq!(targets.len(), batch.pair_count(), "one target per pair");
        assert_eq!(pair_document.len(), batch.pair_count(), "one document index per pair");
        let device = source.device();
        let mut known = Vec::new();
        let mut labels = Vec::new();
        let mut docs = Vec::new();
        let mut counts = vec![0usize; documents];
        for (index, (&target, &doc)) in targets.iter().zip(pair_document).enumerate() {
            if target == LinkTarget::Unknown { continue; }
            known.push(index);
            labels.push(f32::from(u8::from(target == LinkTarget::Same)));
            docs.push(doc as i32);
            counts[doc] += 1;
        }
        if known.is_empty() {
            return Tensor::zeros([documents], &device);
        }
        let logits = self.score(source, batch, &known, type_probabilities).cast(burn::tensor::DType::F32);
        let labels_t = Tensor::<1>::from_data(TensorData::new(labels, [known.len()]), &device);
        let per_pair = burn::tensor::activation::softplus(logits.clone(), 1.0) - logits * labels_t;
        let doc_indices = crate::plan::int(docs, [known.len()], &device);
        let summed = Tensor::<1>::zeros([documents], &device)
            .select_assign(0, doc_indices, per_pair, burn::tensor::IndexingUpdateOp::Add);
        let denom = Tensor::<1>::from_data(
            TensorData::new(counts.into_iter().map(|c| c.max(1) as f32).collect::<Vec<_>>(), [documents]),
            &device,
        );
        summed / denom
    }
}

/// One linked entity: its mentions (ascending indices into the batch) and their unchanged byte spans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedEntity {
    pub row: usize,
    pub document: usize,
    pub mentions: Vec<usize>,
    pub byte_spans: Vec<(usize, usize)>,
}

/// Entity grouping of all mentions of a batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedEntities {
    /// Entity index of each mention.
    pub entity_of_mention: Vec<usize>,
    /// Entities ordered by `(row, document, smallest mention index)`.
    pub entities: Vec<LinkedEntity>,
}

/// Simplification R22 (design choice): this exact calculation assumes independent pairwise links, which pairwise BCE does not establish; transitive closure can connect a pair without a selected direct edge.
/// The number of decided links among one document's pairs, `probabilities` sorted descending: the
/// decision is derived from the probabilities by the exact expected-F1 rule (the owner's rule of
/// 2026-11-19 for inclusion, applied to links), with no threshold. Each pair is scored and trained
/// alone (`link_targets`); using independent Bernoulli links is a decision surrogate, not a
/// joint law established by that training. Under this assumption an F1-optimal set holds the most
/// probable pairs (Lewis 1995, the probability ranking principle for F), so only its size k is chosen. With A the true links among the k and
/// B the rest, E[F1_k] = E[2A / (k + A + B)] for k ≥ 1, and 1/(k + s) = ∫₀¹ x^{k+s−1} dx gives
/// E[F1_k] = 2 ∫₀¹ x^k G(x) Σ_{i<k} p_i / (1 − p_i + p_i x) dx, G(x) = Π_i (1 − p_i + p_i x).
/// The count law evaluates the integral by adding each coefficient's contribution to its decision size.
/// E[F1_0] = P(no true link) = G(0): an empty decision against no true link scores 1, as in the
/// inclusion decision (`extract::decision`). Ties keep the smaller k.
pub fn decided_links(probabilities: &[f64]) -> usize {
    let scores=link_f1_by_size(probabilities);
    (0..scores.len()).fold(0,|best,k|if scores[k]>scores[best] {k}else{best})
}

fn link_f1_by_size(probabilities:&[f64])->Vec<f64>{
    let n=probabilities.len();
    let mut count=vec![0.0;n+1];
    count[0]=1.0;
    for (i,&p) in probabilities.iter().enumerate() {
        for size in (1..=i+1).rev() {count[size]=count[size]*(1.0-p)+count[size-1]*p;}
        count[0]*=1.0-p;
    }
    let mut scores=Vec::with_capacity(n+1);
    scores.push(count[0]);
    let mut included=vec![0.0;n+1];
    for (i,&p) in probabilities.iter().enumerate() {
        // Divide the total-count polynomial by this Bernoulli factor. Use the
        // larger coefficient as denominator so each recurrence has gain <= 1.
        if p>0.0 {
            let absent=1.0-p;
            let mut previous=0.0;
            if absent>=p {
                for size in 1..=n {
                    previous=((count[size-1]-p*previous)/absent).max(0.0);
                    included[size]+=p*previous;
                }
            }else{
                for size in (1..=n).rev() {
                    previous=((count[size]-absent*previous)/p).max(0.0);
                    included[size]+=p*previous;
                }
            }
        }
        let k=i+1;
        scores.push((1..=n).map(|size|2.0*included[size]/(k+size) as f64).sum());
    }
    scores
}

/// Gauss–Legendre nodes and weights of `n` points on [0, 1] (Newton on P_n from the
/// cos(π(i + 3/4)/(n + 1/2)) start).
#[cfg(test)]
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n).map(|i| {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        // The cosine seed converges in a few steps. Fail explicitly if floating-point
        // arithmetic stalls rather than leaving extraction in an unending loop.
        for _ in 0..64 {
            let (mut current, mut previous) = (1.0, 0.0);
            for j in 1..=n {
                (current, previous) = (((2 * j - 1) as f64 * z * current - (j - 1) as f64 * previous) / j as f64, current);
            }
            let derivative = n as f64 * (z * current - previous) / (z * z - 1.0);
            let step = current / derivative;
            z -= step;
            if step.abs() < 1e-15 {
                return ((1.0 - z) / 2.0, 1.0 / ((1.0 - z * z) * derivative * derivative));
            }
        }
        panic!("Gauss–Legendre root {i} of degree {n} did not converge");
    }).collect()
}

/// Connected components of the decided links: per document, the `decided_links` most probable
/// pairs. A mention without a link is its own entity.
pub fn link_groups(batch: &LinkBatch, probabilities: &[f32]) -> LinkedEntities {
    assert_eq!(probabilities.len(), batch.pair_count(), "one probability per pair");
    let count = batch.mentions.len();
    let mut documents = BTreeMap::<(usize, usize), Vec<usize>>::new();
    for (index, &(first, _)) in batch.pairs.iter().enumerate() {
        documents.entry((batch.mentions[first].row, batch.mentions[first].document)).or_default().push(index);
    }
    let mut links = Vec::new();
    for mut pairs in documents.into_values() {
        pairs.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]).then(a.cmp(&b)));
        let decided = decided_links(&pairs.iter().map(|&index| f64::from(probabilities[index])).collect::<Vec<_>>());
        links.extend(pairs[..decided].iter().map(|&index| batch.pairs[index]));
    }
    // Simplification R22 (continued): selected pair edges become entity identity by transitive
    // closure; components can merge mentions without a selected direct edge between them.
    let component = connected_components(count, links.into_iter());
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|&index| (batch.mentions[index].row, batch.mentions[index].document, index));
    let mut entity_of_component = vec![usize::MAX; count];
    let mut entity_of_mention = vec![0; count];
    let mut entities: Vec<LinkedEntity> = Vec::new();
    for index in order {
        let mention = &batch.mentions[index];
        let group = component[index];
        if entity_of_component[group] == usize::MAX {
            entity_of_component[group] = entities.len();
            entities.push(LinkedEntity { row: mention.row, document: mention.document, mentions: Vec::new(), byte_spans: Vec::new() });
        }
        let entity = entity_of_component[group];
        entity_of_mention[index] = entity;
        entities[entity].mentions.push(index);
        entities[entity].byte_spans.push((mention.byte_start, mention.byte_end));
    }
    LinkedEntities { entity_of_mention, entities }
}

#[cfg(test)]
#[path = "same_entity_tests.rs"]
mod wave5b_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_gauss_legendre_rules_integrate_polynomials() {
        for n in [70, 71, 256] {
            let rule = gauss_legendre(n);
            assert_eq!(rule.len(), n);
            assert!(rule.iter().all(|&(node, weight)| node > 0.0 && node < 1.0 && weight > 0.0 && weight.is_finite()));
            assert!(rule.windows(2).all(|pair| pair[0].0 < pair[1].0));
            for power in [0, 1, 5, 2 * n as i32 - 1] {
                let integrated: f64 = rule.iter().map(|&(node, weight)| weight * node.powi(power)).sum();
                assert!((integrated - 1.0 / f64::from(power + 1)).abs() < 1e-12, "{n}, {power}: {integrated}");
            }
        }
    }

    fn mention(row: usize, document: usize, tokens: (usize, usize), bytes: (usize, usize), text: &str) -> LinkMention {
        LinkMention {
            row,
            document,
            token_start: tokens.0,
            token_end: tokens.1,
            byte_start: bytes.0,
            byte_end: bytes.1,
            text: text.into(),
        }
    }

    #[test]
    fn exp004_same_entity_raw_span_features_use_overlap_and_packed_positions_cpu(){
        let device=Device::ndarray();
        let linker=SameEntityLinkerConfig::new().with_source_hidden(1).init(&device);
        for (text,covers,span,expected,features) in [
            ("ab",vec![(0,1),(1,2)],(1,2),(3,4),[30.0,30.0,0.0]),
            ("e\u{301}x",vec![(0,3),(0,3),(3,4)],(0,3),(2,4),[20.0,30.0,0.0]),
            ("🙂x",vec![(0,0),(0,0),(0,4),(4,5)],(0,4),(2,5),[20.0,40.0,30.0]),
        ]{
            let mention=LinkMention::from_raw_span(1,1,2,text,covers.into_iter(),span).unwrap();
            assert_eq!((mention.token_start,mention.token_end),expected);
            assert_eq!((mention.row,mention.document,mention.byte_start,mention.byte_end),(1,1,span.0,span.1));
            assert_eq!(mention.text,&text[span.0..span.1]);
            let source=Tensor::<3>::from_data(TensorData::new(
                vec![-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,0.0,10.0,20.0,30.0,40.0,50.0],[2,6,1]),&device);
            assert_eq!(linker.mention_vectors(source,&[mention],&[0]).to_data().try_to_vec::<f32>().unwrap(),features);
        }
        for span in [(0,0),(1,3),(4,5)]{
            assert!(LinkMention::from_raw_span(0,0,0,"🙂",[(0,4)].into_iter(),span).is_none());
        }
    }

    fn features(a: &str, b: &str) -> [f32; LINK_HOST_FEATURES] {
        let batch = LinkBatch::with_pairs(vec![mention(0, 0, (0, 2), (0, 1), a), mention(0, 0, (5, 6), (9, 10), b)], vec![(0, 1)])
            .unwrap();
        batch.host_features(0)
    }

    #[test]
    fn exp004_same_entity_host_features_are_symmetric_and_unicode_aware() {
        let words = ["Straße", "STRASSE", "ΟΔΟΣ", "οδος", "IBM", "International Business Machines", "UN",
            "United Nations", "Union", "日本語", "日本語学", "ab", "AB", "abc", "abcd", "abce", "Bank of America", "BoA"];
        for a in words {
            for b in words {
                assert_eq!(features(a, b), features(b, a), "{a} / {b}");
            }
        }
        let f = features("Straße", "STRASSE");
        assert_eq!((f[EXACT], f[CASEFOLD], f[JACCARD]), (0.0, 1.0, 1.0), "ß folds to ss");
        assert_eq!(features("ΟΔΟΣ", "οδος")[CASEFOLD], 1.0, "final sigma folds like sigma");
        assert_eq!(features("STRAẞE", "strasse")[CASEFOLD], 1.0, "capital sharp s folds to ss");
        assert_eq!(features("Straße", "Strase")[CASEFOLD], 0.0);
        assert_eq!(features("abcd", "abce")[JACCARD], 1.0 / 3.0);
        // Characters, not bytes: {日本語} against {日本語, 本語学}.
        assert_eq!(features("日本語", "日本語学")[JACCARD], 0.5);
        assert_eq!(features("ab", "AB")[JACCARD], 1.0, "short texts match only when equal after folding");
        assert_eq!(features("ab", "abc")[JACCARD], 0.0);
        assert_eq!(features("IBM", "International Business Machines")[ACRONYM], 1.0);
        assert_eq!(features("United Nations", "UN")[ACRONYM], 1.0);
        assert_eq!(features("BoA", "Bank of America")[ACRONYM], 1.0);
        assert_eq!(features("UN", "Union")[ACRONYM], 0.0);
        assert_eq!(features("IBM", "IBM")[EXACT], 1.0);
        // Gap between [0, 2) and [5, 6) is 3 tokens; nested and adjacent spans have gap 0.
        assert_eq!(features("a", "b")[GAP + 3], 1.0);
        let nested = LinkBatch::within_documents(vec![mention(0, 0, (0, 9), (0, 9), "x"), mention(0, 0, (2, 4), (2, 4), "y")]).unwrap();
        assert_eq!(nested.host_features(0)[GAP], 1.0);
    }

    #[test]
    fn exp004_same_entity_pair_list_stays_inside_documents() {
        let mentions = vec![
            mention(0, 0, (0, 1), (0, 2), "A"),
            mention(0, 1, (4, 5), (10, 12), "A"),
            mention(0, 0, (2, 3), (5, 7), "B"),
            mention(1, 0, (0, 1), (0, 2), "A"),
            mention(0, 0, (3, 4), (8, 9), "C"),
        ];
        let batch = LinkBatch::within_documents(mentions.clone()).unwrap();
        assert_eq!(batch.pairs(), [(0, 2), (0, 4), (2, 4)]);
        assert_eq!(LinkBatch::with_pairs(mentions.clone(), vec![(0, 1)]).unwrap_err(), LinkError::PairAcrossDocuments { pair: (0, 1) });
        assert_eq!(LinkBatch::with_pairs(mentions.clone(), vec![(2, 0), (0, 2)]).unwrap_err(), LinkError::PairRepeated { pair: (0, 2) });
        assert_eq!(LinkBatch::with_pairs(mentions.clone(), vec![(4, 4)]).unwrap_err(), LinkError::PairSameMention { mention: 4 });
        assert_eq!(LinkBatch::with_pairs(mentions.clone(), vec![(0, 9)]).unwrap_err(), LinkError::PairMentionMissing { pair: (0, 9), mentions: 5 });
        let selected = batch.select(&[2]);
        assert_eq!((selected.pairs(), selected.host_features(0)), (&[(2, 4)][..], batch.host_features(2)));
        assert_eq!(selected.mentions().len(), 5);
    }

    fn source(device: &Device, rows: usize, tokens: usize, hidden: usize) -> Tensor<3> {
        let values: Vec<f32> = (0..rows * tokens * hidden).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
        Tensor::from_data(TensorData::new(values, [rows, tokens, hidden]), device)
    }

    fn values(tensor: Tensor<1>) -> Vec<f32> {
        tensor.into_data().try_to_vec_as::<f32>().expect("float data")
    }

    #[test]
    fn exp004_same_entity_logits_are_exactly_swap_symmetric() {
        let device = Device::ndarray();
        // One pair per tile, so both orders run identically shaped kernels and must agree bitwise.
        let config = SameEntityLinkerConfig::new().with_source_hidden(8).with_entity_types(3).with_pair_chunk(1);
        let linker = config.init(&device);
        let h = source(&device, 1, 12, 8);
        let a = mention(0, 0, (0, 3), (0, 9), "Acme Corp");
        let b = mention(0, 0, (6, 7), (20, 24), "ACME");
        let c = mention(0, 0, (8, 11), (30, 40), "Acme Corporation");
        let types = |rows: [[f32; 3]; 3]| Tensor::<2>::from_data(TensorData::new(rows.concat(), [3, 3]), &device);
        let forward = LinkBatch::within_documents(vec![a.clone(), b.clone(), c.clone()]).unwrap();
        let reversed = LinkBatch::within_documents(vec![c, b, a]).unwrap();
        let p = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]];
        let logits = values(linker.forward(h.clone(), &forward, Some(types(p))));
        let swapped = values(linker.forward(h.clone(), &reversed, Some(types([p[2], p[1], p[0]]))));
        // Pairs (a,b) (a,c) (b,c) appear in the reversed batch as (b,a)=(1,2), (c,a)=(0,2), (c,b)=(0,1).
        assert_eq!(logits, [swapped[2], swapped[1], swapped[0]]);
        assert!(logits.iter().all(|logit| logit.is_finite()));

        // The execution tile does not change the result.
        let mut whole = config.with_pair_chunk(4096).init(&device);
        whole.mlp = linker.mlp.clone();
        whole.output = linker.output.clone();
        let tiled = values(whole.forward(h, &forward, Some(types(p))));
        for (x, y) in tiled.iter().zip(&logits) {
            assert!((x - y).abs() <= 1e-5 * (1.0 + y.abs()), "tile size changed a logit: {x} vs {y}");
        }
    }

    #[test]
    fn exp004_same_entity_degenerate_inputs_give_finite_features_and_gradients() {
        // Empty texts, one-token mentions, identical and overlapping spans, a far gap and one-hot type rows.
        let empty = features("", "");
        assert_eq!((empty[EXACT], empty[CASEFOLD], empty[JACCARD], empty[ACRONYM]), (1.0, 1.0, 1.0, 0.0));
        for (a, b) in [("", "abc"), ("", "a"), ("a", "b"), ("-", " "), ("", " - ")] {
            let f = features(a, b);
            assert!(f.iter().all(|v| v.is_finite()), "{a:?} / {b:?}: {f:?}");
            assert_eq!(f[JACCARD], 0.0, "{a:?} / {b:?}");
        }
        // Zero-width token or byte spans are rejected before any feature is computed.
        assert_eq!(
            LinkBatch::within_documents(vec![mention(0, 0, (3, 3), (0, 1), "x")]).unwrap_err(),
            LinkError::EmptyTokenSpan { mention: 0 }
        );
        assert_eq!(
            LinkBatch::within_documents(vec![mention(0, 0, (3, 4), (5, 5), "x")]).unwrap_err(),
            LinkError::EmptyByteSpan { mention: 0 }
        );

        let device = Device::ndarray().autodiff();
        let linker = SameEntityLinkerConfig::new().with_source_hidden(4).with_entity_types(2).init(&device);
        let tokens = 6000;
        let h = source(&device, 1, tokens, 4).require_grad();
        let batch = LinkBatch::within_documents(vec![
            mention(0, 0, (0, 1), (0, 1), ""),
            mention(0, 0, (0, 1), (0, 1), ""),
            mention(0, 0, (0, 3), (0, 3), "a"),
            mention(0, 0, (5998, 6000), (9000, 9002), "ab"),
        ])
        .unwrap();
        for pair in 0..batch.pair_count() {
            assert!(batch.host_features(pair).iter().all(|v| v.is_finite()));
            assert_eq!(batch.host_features(pair)[GAP..LEGACY_LINK_FEATURES].iter().sum::<f32>(), 1.0, "one gap bucket per pair");
        }
        let types = Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.5], [4, 2]), &device);
        let targets = link_targets(&batch, &[Some(0), Some(0), Some(1), Some(1)]);
        let loss = linker.training_loss(h.clone(), &batch, Some(types), &targets);
        assert_eq!(loss.known_pairs, batch.pair_count());
        let value = values(loss.loss.clone());
        assert!(value[0].is_finite(), "loss {value:?}");
        let gradients = loss.loss.backward();
        let gradient = h.grad(&gradients).expect("source gradient").into_data().try_to_vec_as::<f32>().expect("float data");
        assert!(gradient.iter().all(|g| g.is_finite()), "non-finite source gradient");
        let head = linker.output.weight.val().grad(&gradients).expect("head gradient");
        assert!(head.into_data().try_to_vec_as::<f32>().expect("float data").iter().all(|g| g.is_finite()));
    }

    #[test]
    fn exp004_same_entity_interior_mean_excludes_endpoint_tokens() {
        let device = Device::ndarray().autodiff();
        let linker = SameEntityLinkerConfig::new().with_source_hidden(3).init(&device);
        let h = source(&device, 1, 10, 3).require_grad();
        let host = h.clone().into_data().try_to_vec_as::<f32>().expect("float data");
        let token = |t: usize| &host[t * 3..(t + 1) * 3];
        // 4-token mention [1, 5): interior tokens 2 and 3. Mentions of 2 and 1 tokens have an empty interior.
        let mentions =
            [mention(0, 0, (1, 5), (0, 9), "a b c d"), mention(0, 0, (6, 8), (12, 15), "e f"), mention(0, 0, (9, 10), (17, 18), "g")];
        let vectors = linker.mention_vectors(h.clone(), &mentions, &[0, 1, 2]);
        let got = vectors.clone().into_data().try_to_vec_as::<f32>().expect("float data");
        let row = |m: usize| &got[m * 9..(m + 1) * 9];
        assert_eq!(&row(0)[0..3], token(1));
        assert_eq!(&row(0)[3..6], token(4));
        for c in 0..3 {
            let expected = (token(2)[c] + token(3)[c]) / 2.0;
            assert!((row(0)[6 + c] - expected).abs() <= 1e-6 * (1.0 + expected.abs()), "interior {c}: {} vs {expected}", row(0)[6 + c]);
        }
        assert_eq!((&row(1)[0..3], &row(1)[3..6], &row(1)[6..9]), (token(6), token(7), &[0.0f32; 3][..]));
        assert_eq!((&row(2)[0..3], &row(2)[3..6], &row(2)[6..9]), (token(9), token(9), &[0.0f32; 3][..]));

        // Gradient of the 4-token interior reaches only tokens 2 and 3 (0.5 each); its endpoints and every other
        // token get zero up to FP32 cancellation of the prefix-sum difference.
        let interior = vectors.slice([0..1, 6..9]).sum();
        let gradients = interior.backward();
        let gradient = h.grad(&gradients).expect("source gradient").into_data().try_to_vec_as::<f32>().expect("float data");
        for t in 0..10 {
            let expected = if t == 2 || t == 3 { 0.5 } else { 0.0 };
            for &g in &gradient[t * 3..(t + 1) * 3] {
                assert!((g - expected).abs() <= 1e-6, "token {t}: gradient {g}, expected {expected}");
            }
        }
    }

    #[test]
    fn exp004_same_entity_nonfinite_unused_tokens_preserve_real_head_values_and_gradients_cpu() {
        let device = Device::ndarray().autodiff();
        let mut linker = SameEntityLinkerConfig::new().with_source_hidden(4).with_entity_types(2).init(&device);
        // Only the exact clean/dirty comparison disables stochastic dropout.
        linker.mlp.first_dropout.prob = 0.0;
        linker.mlp.second_dropout.prob = 0.0;
        let batch = LinkBatch::within_documents(vec![
            mention(0, 0, (3, 7), (3, 7), "long"),
            mention(0, 0, (8, 9), (8, 9), "one"),
            mention(0, 0, (11, 13), (11, 13), "two"),
            mention(0, 0, (1, 2), (1, 2), "unknown"),
        ]).unwrap();
        let targets = link_targets(&batch, &[Some(0), Some(0), Some(1), None]);
        let selected = [0, 1, 3];
        assert_eq!(selected.iter().filter(|&&pair| targets[pair] != LinkTarget::Unknown).count(), 3);
        // Includes leading/trailing gaps, an unknown-only mention and a whole unused physical row.
        let used = |token: usize| (3..7).contains(&token) || token == 8 || (11..13).contains(&token);
        let evaluate = |dirty: bool| {
            let data = (0..2 * 16 * 4).map(|index| {
                if index < 16 * 4 && used(index / 4) {
                    ((index * 37 % 101) as f32 / 50.0) - 1.0
                } else if dirty {
                    [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][index % 3]
                } else { 0.0 }
            }).collect::<Vec<_>>();
            let input = Tensor::<3>::from_data(TensorData::new(data, [2, 16, 4]), &device).require_grad();
            let missing = if dirty { f32::NAN } else { 0.0 };
            let types = Tensor::<2>::from_data(TensorData::new(
                vec![1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, missing, missing], [4, 2]), &device).require_grad();
            let logits = values(linker.score(input.clone(), &batch, &selected, Some(types.clone())));
            let loss = linker.training_loss(input.clone(), &batch, Some(types.clone()), &targets);
            assert_eq!((loss.known_pairs, loss.positive_pairs), (3, 1));
            let loss_value = values(loss.loss.clone());
            assert!(logits.iter().chain(&loss_value).all(|value| value.is_finite()));
            let gradients = loss.loss.backward();
            let source_gradient = input.grad(&gradients).expect("actual source gradient")
                .into_data().try_to_vec_as::<f32>().unwrap();
            let type_gradient = types.grad(&gradients).expect("actual type gradient")
                .into_data().try_to_vec_as::<f32>().unwrap();
            for (index, &value) in source_gradient.iter().enumerate() {
                assert!(value.is_finite(), "source gradient {index}");
                if index >= 16 * 4 || !used(index / 4) { assert_eq!(value, 0.0, "unused source gradient {index}"); }
            }
            assert!(source_gradient.iter().any(|&value| value != 0.0));
            assert!(type_gradient.iter().all(|value| value.is_finite()));
            assert_eq!(&type_gradient[6..], &[0.0, 0.0]);
            let mut parameters = Vec::new();
            macro_rules! parameter {
                ($tensor:expr) => {{
                    let data = $tensor.grad(&gradients).expect("actual head parameter gradient")
                        .into_data().try_to_vec_as::<f32>().unwrap();
                    assert!(data.iter().all(|value| value.is_finite()), "nonfinite actual head gradient");
                    parameters.push(data);
                }};
            }
            parameter!(linker.mlp.first.weight.val());
            parameter!(linker.mlp.first.bias.as_ref().unwrap().val());
            parameter!(linker.mlp.first_norm.gamma.val());
            parameter!(linker.mlp.first_norm.beta.as_ref().unwrap().val());
            parameter!(linker.mlp.second.weight.val());
            parameter!(linker.mlp.second.bias.as_ref().unwrap().val());
            parameter!(linker.mlp.second_norm.gamma.val());
            parameter!(linker.mlp.second_norm.beta.as_ref().unwrap().val());
            parameter!(linker.output.weight.val());
            parameter!(linker.output.bias.as_ref().unwrap().val());
            for index in [0, 4, 8] { assert!(parameters[index].iter().any(|&value| value != 0.0)); }
            parameters.push(source_gradient);
            parameters.push(type_gradient);
            (logits, loss_value, parameters)
        };
        let clean = evaluate(false);
        let dirty = evaluate(true);
        for (&actual, &expected) in dirty.0.iter().chain(&dirty.1).zip(clean.0.iter().chain(&clean.1)) {
            assert!((actual - expected).abs() <= 1e-6 * (1.0 + expected.abs()));
        }
        for (actual, expected) in dirty.2.iter().zip(&clean.2) {
            for (&actual, &expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() <= 1e-6 * (1.0 + expected.abs()));
            }
        }
    }

    #[test]
    fn exp004_same_entity_unknown_pairs_give_zero_loss_and_gradient() {
        let device = Device::ndarray().autodiff();
        let linker = SameEntityLinkerConfig::new().with_source_hidden(4).init(&device);
        let h = source(&device, 1, 10, 4).require_grad();
        let batch = LinkBatch::within_documents(vec![
            mention(0, 0, (0, 2), (0, 5), "Alice"),
            mention(0, 0, (3, 4), (10, 13), "she"),
            mention(0, 0, (6, 8), (20, 25), "Alice"),
        ])
        .unwrap();
        // Mention 1 has no unambiguous gold identity; only the pair (0, 2) is known.
        let targets = link_targets(&batch, &[Some(4), None, Some(4)]);
        assert_eq!(targets, [LinkTarget::Unknown, LinkTarget::Same, LinkTarget::Unknown]);
        assert_eq!(link_targets(&batch, &[Some(4), Some(5), Some(4)])[0], LinkTarget::Different);

        let loss = linker.training_loss(h.clone(), &batch, None, &targets);
        assert_eq!((loss.known_pairs, loss.positive_pairs), (1, 1));
        let gradients = loss.loss.backward();
        let gradient = h.grad(&gradients).expect("source gradient").into_data().try_to_vec_as::<f32>().expect("float data");
        // Only tokens of the known pair's mentions ([0, 2) and [6, 8)) carry gradient. The unknown-only mention at
        // token 3 and the other tokens get zero up to FP32 cancellation of the prefix-sum difference.
        let largest = gradient.iter().fold(0.0f32, |m, g| m.max(g.abs()));
        assert!(largest > 0.0);
        for token in [2, 3, 4, 5, 8, 9] {
            let row = &gradient[token * 4..(token + 1) * 4];
            assert!(row.iter().all(|g| g.abs() <= 1e-6 * largest), "token {token} got gradient {row:?}");
        }
        assert!(gradient[0..2 * 4].iter().any(|g| g.abs() > 1e-6 * largest));
        assert!(linker.output.weight.val().grad(&gradients).is_some(), "a known pair must train the head");

        let unknown = linker.training_loss(h.clone(), &batch, None, &[LinkTarget::Unknown; 3]);
        assert_eq!((unknown.known_pairs, unknown.positive_pairs), (0, 0));
        assert_eq!(values(unknown.loss.clone()), [0.0]);
        // With an unrelated anchor in the same backward pass, the head and the source get no gradient from it:
        // the all-unknown loss is a true constant, so the optimizer sees no head gradient at all.
        let anchor = h.clone().sum().mul_scalar(0.0);
        let gradients = (anchor + unknown.loss).backward();
        assert!(linker.output.weight.val().grad(&gradients).is_none(), "head received a gradient");
        assert!(linker.mlp.first.weight.val().grad(&gradients).is_none(), "MLP received a gradient");
        let source = h.grad(&gradients).expect("anchor gradient").into_data().try_to_vec_as::<f32>().expect("float data");
        assert!(source.iter().all(|&g| g == 0.0));
    }

    #[test]
    fn mention_interior_values_and_gradients_ignore_other_packed_documents() {
        let device = Device::ndarray().autodiff();
        let linker = SameEntityLinkerConfig::new().with_source_hidden(1).init(&device);
        let mentions = [
            mention(0, 0, (0, 3), (0, 3), "abc"),
            mention(0, 1, (4, 8), (0, 4), "defg"),
        ];
        let source = Tensor::<3>::from_data(
            TensorData::new(vec![0.0f32, 1e20, 0.0, f32::NAN, 0.0, 3.0, 5.0, 0.0, f32::NAN], [1, 9, 1]),
            &device,
        ).require_grad();
        let vectors = linker.mention_vectors(source.clone(), &mentions, &[0, 1]);
        let target = vectors.slice([1..2, 2..3]);
        assert_eq!(target.clone().to_data().try_to_vec_as::<f32>().unwrap(), vec![4.0]);
        let gradients = target.sum().backward();
        assert_eq!(source.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn exp004_same_entity_groups_are_transitive_and_keep_byte_spans() {
        let mentions = vec![
            mention(0, 0, (0, 1), (0, 5), "Alice"),
            mention(0, 0, (2, 3), (10, 15), "Alice"),
            mention(0, 1, (5, 6), (30, 33), "Bob"),
            mention(0, 0, (3, 4), (20, 23), "she"),
            mention(0, 0, (4, 5), (25, 28), "Eve"),
            mention(1, 0, (0, 1), (0, 5), "Alice"),
        ];
        let batch = LinkBatch::within_documents(mentions).unwrap();
        assert_eq!(batch.pairs(), [(0, 1), (0, 3), (0, 4), (1, 3), (1, 4), (3, 4)]);
        // Sorted 0.9 (0–1), 0.8 (1–3), 0.3, 0.2, 0.1, 0.05: E[F1_k] for k = 0..6 is 0.0096, 0.5534,
        // 0.7804, 0.7323, 0.6739, 0.6078, 0.5470 (enumeration), so 0–1 and 1–3 are the links and
        // 0–3 is not: 3 still joins 0 through 1. Eve stays alone.
        let groups = link_groups(&batch, &[0.9, 0.1, 0.2, 0.8, 0.05, 0.3]);
        assert_eq!(groups.entity_of_mention, [0, 0, 2, 0, 1, 3]);
        assert_eq!(
            groups.entities,
            [
                LinkedEntity { row: 0, document: 0, mentions: vec![0, 1, 3], byte_spans: vec![(0, 5), (10, 15), (20, 23)] },
                LinkedEntity { row: 0, document: 0, mentions: vec![4], byte_spans: vec![(25, 28)] },
                LinkedEntity { row: 0, document: 1, mentions: vec![2], byte_spans: vec![(30, 33)] },
                LinkedEntity { row: 1, document: 0, mentions: vec![5], byte_spans: vec![(0, 5)] },
            ]
        );
        let none = link_groups(&batch, &[0.0; 6]);
        assert_eq!(none.entities.len(), 6);
    }
    /// The decided links against enumeration: over every outcome of independent links and every
    /// subset of pairs, no subset has a higher expected F1 than the decided top-k, whose expected F1
    /// the quadrature gives exactly.
    #[test]
    fn decided_links_maximise_expected_f1() {
        let expected = |p: &[f64], chosen: u32| (0..1u32 << p.len()).map(|truth| {
            let mass = (0..p.len()).map(|i| if truth >> i & 1 == 1 { p[i] } else { 1.0 - p[i] }).product::<f64>();
            let (both, decided, true_links) = ((truth & chosen).count_ones(), chosen.count_ones(), truth.count_ones());
            mass * if decided + true_links == 0 { 1.0 } else { 2.0 * both as f64 / (decided + true_links) as f64 }
        }).sum::<f64>();
        let mut seed = 7u64;
        let mut uniform = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 11) as f64 / (1u64 << 53) as f64 };
        for n in 1..=7 {
            for _ in 0..20 {
                let mut p = (0..n).map(|_| uniform().powi(2)).collect::<Vec<_>>();
                p.sort_by(|a, b| b.total_cmp(a));
                let k = decided_links(&p);
                let best = (0..1u32 << n).map(|chosen| expected(&p, chosen)).fold(f64::NEG_INFINITY, f64::max);
                let top = expected(&p, (1u32 << k) - 1);
                assert!((top - best).abs() < 1e-12, "n {n} {p:?}: top-{k} {top} vs best {best}");
            }
        }
        assert_eq!(decided_links(&[0.9, 0.8, 0.3, 0.2, 0.1, 0.05]), 2);
        assert_eq!(decided_links(&[]), 0);
    }

    #[test]
    #[ignore="Controlled GPU lexical comparison; requires DRE_TEST_GPU=1"]
    fn terminal_link_gpu_lexicals_match_unicode_scalar_oracle() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device();
        let words=["","a","ab","AB","abc","abcd","abce","Straße","STRASSE","STRAẞE","ΟΔΟΣ","οδος",
            "IBM","International Business Machines","UN","United Nations","Union","日本語","日本語学",
            "Bank of America","BoA","🙂","e\u{301}","é","-"," - ","B2","Bank 2","İB","İstanbul Bank"];
        let mentions=words.iter().enumerate().map(|(i,text)|
            mention(0,0,(i*i*13,i*i*13+1+i%4),(i*100,i*100+1),text)).collect::<Vec<_>>();
        let batch=LinkBatch::within_documents(mentions.clone()).unwrap();
        let prepared=text_features::PreparedText::new(mentions.iter(),&device);
        let index=|reverse:bool|crate::plan::int(batch.pairs().iter().map(|&(a,b)|if reverse{b as i32}else{a as i32}).collect(),[batch.pair_count()],&device);
        let actual=prepared.features(index(false),index(true)).to_data().try_to_vec_as::<f32>().unwrap();
        let reversed=prepared.features(index(true),index(false)).to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(actual,reversed,"all lexical features are exactly swap symmetric");
        for (row,&(a,b)) in batch.pairs().iter().enumerate(){
            let expected=pair_host_features(&mentions[a],&mentions[b],&MentionText::new(&mentions[a].text),&MentionText::new(&mentions[b].text));
            for (feature,(&actual,&expected)) in actual[row*LINK_HOST_FEATURES..(row+1)*LINK_HOST_FEATURES].iter().zip(&expected).enumerate(){
                assert!((actual-expected).abs()<=1e-7,"{} / {} feature {feature}: {actual} != {expected}",mentions[a].text,mentions[b].text);
            }
        }
    }

    #[test]
    #[ignore="Controlled GPU requested-pair MLP comparison; requires DRE_TEST_GPU=1"]
    fn terminal_link_cached_requested_pairs_match_scalar_feature_mlp_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device();device.seed(132);
        let linker=SameEntityLinkerConfig::new().with_source_hidden(8).with_pair_chunk(31).init(&device);
        let words=["Straße","STRASSE","IBM","International Business Machines","日本語","日本語学","e\u{301}","é"];
        let mentions=(0..64).map(|i|mention(0,0,(i*2,i*2+1+i%4),(i*8,i*8+1),words[i%words.len()])).collect::<Vec<_>>();
        let prepared=linker.prepare_mentions(source(&device,1,132,8),&mentions,None);
        // Unselected inventory rows stay prepared, but never enter these pair lists.
        for selected in [vec![0,3,5,19,63],vec![3,5,19],vec![0,3,5,19,62],vec![63,0]] {
            let pairs=selected.iter().enumerate().flat_map(|(i,&a)|selected[i+1..].iter().map(move |&b|(a,b))).collect::<Vec<_>>();
            let actual=values(linker.score_prepared(&prepared,&pairs));
            let mut expected=Vec::new();
            for tile in pairs.chunks(linker.pair_chunk) {
                let index=|right:bool|crate::plan::int(tile.iter().map(|&(a,b)|if right{b as i32}else{a as i32}).collect(),[tile.len()],&device);
                let host=tile.iter().flat_map(|&(a,b)|pair_host_features(&mentions[a],&mentions[b],
                    &MentionText::new(&mentions[a].text),&MentionText::new(&mentions[b].text))).collect::<Vec<_>>();
                let input=Tensor::cat(vec![symmetric_features(prepared.vectors.clone().select(0,index(false)),
                    prepared.vectors.clone().select(0,index(true))),Tensor::from_data(TensorData::new(host,[tile.len(),LINK_HOST_FEATURES]),&device)],1);
                expected.extend(values(binary_output_logits(&linker.mlp,&linker.output,input)));
            }
            for (&actual,&expected) in actual.iter().zip(&expected) {
                assert!((actual-expected).abs()<=2e-5*(1.0+expected.abs()),"{actual} versus {expected}");
                if expected.abs()>1e-4{assert_eq!(actual>=0.0,expected>=0.0,"logit signs agree");}
            }
        }
    }
}

