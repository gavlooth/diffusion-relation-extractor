//! Temperature-balanced language sampling and bucketing by token length and candidate-pair count
//! (spec §8.3, PLAN M5 `sampling_bucketing`).
//!
//! Sampling: language `l` with corpus share `p_l` is drawn with probability `q_l ∝ p_l^(1/temperature)`, then a
//! document of that language uniformly. Bucketing: drawn documents wait in a pool of `pool_batches · B`
//! documents; each batch takes the oldest waiting document plus the waiting documents of the same
//! (length, candidate) bucket in arrival order, and completes from the nearest buckets if its own bucket has too
//! few. Every drawn document leaves the pool within `pool_batches` batches, so the emitted language frequencies
//! follow `q` while batches stay mostly bucket-pure.

use std::collections::VecDeque;

use rand::Rng;
use rand::rngs::StdRng;

use crate::config::SamplingConfig;
use crate::train::synthetic::Language;

/// What the sampler needs to know about one document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocumentStats {
    pub language: Language,
    pub tokens: usize,
    pub candidates: usize,
}

/// Length bucket and candidate-count bucket of a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BucketKey {
    pub length: usize,
    pub candidates: usize,
}

impl BucketKey {
    pub fn of(stats: &DocumentStats, config: &SamplingConfig) -> Self {
        let length = stats.tokens.div_ceil(config.length_bucket.max(1));
        let candidates = config
            .candidate_buckets
            .iter()
            .position(|&limit| stats.candidates <= limit)
            .unwrap_or(config.candidate_buckets.len());
        Self { length, candidates }
    }

    fn distance(&self, other: &BucketKey) -> (usize, usize) {
        (self.length.abs_diff(other.length), self.candidates.abs_diff(other.candidates))
    }
}

/// Batch row length: the longest document rounded up to the length bucket, never above `max_tokens`.
pub fn padded_length(longest: usize, length_bucket: usize, max_tokens: usize) -> usize {
    longest.div_ceil(length_bucket.max(1)).saturating_mul(length_bucket.max(1)).min(max_tokens).max(longest)
}

/// Draws documents with temperature-balanced language probabilities.
#[derive(Debug, Clone)]
pub struct LanguageSampler {
    languages: Vec<Language>,
    documents: Vec<Vec<usize>>,
    target: Vec<f64>,
}

impl LanguageSampler {
    pub fn new(stats: &[DocumentStats], temperature: f64) -> Self {
        assert!(temperature > 0.0, "language temperature must be positive");
        let mut languages: Vec<Language> = stats.iter().map(|s| s.language).collect();
        languages.sort();
        languages.dedup();
        let documents: Vec<Vec<usize>> = languages
            .iter()
            .map(|&language| (0..stats.len()).filter(|&i| stats[i].language == language).collect())
            .collect();
        let total = stats.len() as f64;
        let weights: Vec<f64> =
            documents.iter().map(|docs| (docs.len() as f64 / total).powf(1.0 / temperature)).collect();
        let sum: f64 = weights.iter().sum();
        let target = weights.iter().map(|w| w / sum).collect();
        Self { languages, documents, target }
    }

    /// `(language, q_l)` for every language present.
    pub fn target(&self) -> Vec<(Language, f64)> {
        self.languages.iter().copied().zip(self.target.iter().copied()).collect()
    }

    pub fn draw(&self, rng: &mut StdRng) -> usize {
        let mut draw: f64 = rng.random();
        let mut language = self.languages.len() - 1;
        for (index, &q) in self.target.iter().enumerate() {
            draw -= q;
            if draw < 0.0 {
                language = index;
                break;
            }
        }
        let documents = &self.documents[language];
        documents[rng.random_range(0..documents.len())]
    }
}

/// Produces batches of document indices (see the module documentation).
#[derive(Debug, Clone)]
pub struct BucketBatcher {
    sampler: LanguageSampler,
    keys: Vec<BucketKey>,
    pool: VecDeque<usize>,
    pool_size: usize,
    batch: usize,
}

impl BucketBatcher {
    pub fn new(stats: &[DocumentStats], config: &SamplingConfig, batch: usize) -> Self {
        assert!(batch > 0 && !stats.is_empty(), "batch size and corpus must be non-empty");
        Self {
            sampler: LanguageSampler::new(stats, config.language_temperature),
            keys: stats.iter().map(|s| BucketKey::of(s, config)).collect(),
            pool: VecDeque::new(),
            pool_size: config.pool_batches.max(1) * batch,
            batch,
        }
    }

    pub fn sampler(&self) -> &LanguageSampler {
        &self.sampler
    }

    pub fn key(&self, document: usize) -> BucketKey {
        self.keys[document]
    }

    pub fn next_batch(&mut self, rng: &mut StdRng) -> Vec<usize> {
        while self.pool.len() < self.pool_size {
            let document = self.sampler.draw(rng);
            self.pool.push_back(document);
        }
        let anchor = self.keys[self.pool[0]];
        let mut order: Vec<usize> = (0..self.pool.len()).collect();
        // Stable: equal distances keep arrival order, and the oldest document (distance 0) comes first.
        order.sort_by_key(|&slot| anchor.distance(&self.keys[self.pool[slot]]));
        let mut chosen: Vec<usize> = order.into_iter().take(self.batch).collect();
        let batch = chosen.iter().map(|&slot| self.pool[slot]).collect();
        chosen.sort_unstable_by(|a, b| b.cmp(a));
        for slot in chosen {
            self.pool.remove(slot);
        }
        batch
    }
}
