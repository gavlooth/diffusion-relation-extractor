//! Factorized FP32 graph energy and optional first-order guidance (spec §7.1, §8.1).
//! Pair features already contain both entity vectors and immutable document context.
use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, activation::{softmax, softplus}};
use rand::Rng;
use crate::plan::{SlotPlan, float, int};

#[derive(Config, Debug)]
pub struct EnergyGuidanceConfig {
    pub hidden: usize,
    pub labels: usize,
}

impl EnergyGuidanceConfig {
    pub fn init(&self, device: &Device) -> EnergyGuidance {
        assert!(self.hidden > 0 && self.labels > 1);
        EnergyGuidance {
            local: LinearConfig::new(self.hidden, self.labels).init(device),
            interaction: LinearConfig::new(self.labels, self.labels).with_bias(false).init(device),
            rule_weights: Param::from_tensor(Tensor::zeros([4], device)),
        }
    }
}

/// A small conditional local scorer plus a symmetric bilinear label compatibility term.
#[derive(Module, Debug)]
pub struct EnergyGuidance {
    pub local: Linear,
    pub interaction: Linear,
    /// Learned coefficients for nonmandatory type, antisymmetry, exclusion, cardinality features.
    pub rule_weights: Param<Tensor<1>>,
}

/// Upload once per plan, reuse for ranking and all guidance steps. Edges are unique, undirected,
/// non-self entity-sharing edges; packed documents and padding never interact.
#[derive(Debug, Clone)]
pub struct EnergyTopology {
    pub documents: Vec<(usize, usize)>,
    real: Tensor<1, Int>,
    document: Tensor<1, Int>,
    left: Option<Tensor<1, Int>>,
    right: Option<Tensor<1, Int>>,
    edge_document: Option<Tensor<1, Int>>,
    valid: Tensor<2>,
    batch: usize,
    slots: usize,
}

impl EnergyTopology {
    pub fn from_plan(plan: &SlotPlan, device: &Device) -> Self {
        let (b, m) = (plan.batch(), plan.slots_per_row());
        let mut documents = Vec::new();
        let mut real = Vec::new();
        let mut document = Vec::new();
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut edge_document = Vec::new();
        let mut valid = vec![0.0; b * m];
        for (row, slots) in plan.rows().iter().enumerate() {
            for (k, slot) in slots.iter().enumerate() {
                let key = (row, slot.document);
                if documents.last() != Some(&key) { documents.push(key); }
                let d = (documents.len() - 1) as i32;
                let i = row * m + k;
                real.push(i as i32);
                document.push(d);
                valid[i] = 1.0;
                for &j in plan.neighbors(i) {
                    if j > i {
                        left.push(i as i32);
                        right.push(j as i32);
                        edge_document.push(d);
                    }
                }
            }
        }
        let n = real.len();
        let e = left.len();
        Self {
            documents, real: int(real, [n], device), document: int(document, [n], device),
            left: (e > 0).then(|| int(left, [e], device)),
            right: (e > 0).then(|| int(right, [e], device)),
            edge_document: (e > 0).then(|| int(edge_document, [e], device)),
            valid: float(valid, [b * m, 1], device), batch: b, slots: m,
        }
    }

    /// Rebuild only the graph edges after masked pointers resolve. NONE/self pairs have no
    /// neighbors; each remaining edge still connects slots in the same immutable document.
    pub fn from_resolved_pairs(plan: &SlotPlan, pairs: &[Option<(usize,usize)>], device: &Device) -> Self {
        let mut result = Self::from_plan(plan,device);
        assert_eq!(pairs.len(),plan.batch()*plan.slots_per_row());
        let mut left=Vec::new();let mut right=Vec::new();let mut documents=Vec::new();
        for (d,&(row,document)) in result.documents.iter().enumerate() {
            let slots=&plan.rows()[row];
            for (i,s) in slots.iter().enumerate().filter(|(_,s)|s.document==document) {
                let flat=row*plan.slots_per_row()+i;
                let Some((a,b))=pairs[flat] else {continue;};
                for (j,_) in slots.iter().enumerate().skip(i+1).filter(|(_,t)|t.document==s.document) {
                    let other=row*plan.slots_per_row()+j;
                    if let Some((c,e))=pairs[other] {
                        if a==c || a==e || b==c || b==e {left.push(flat as i32);right.push(other as i32);documents.push(d as i32);}
                    }
                }
            }
        }
        let n=left.len();
        result.left=(n>0).then(||int(left,[n],device));
        result.right=(n>0).then(||int(right,[n],device));
        result.edge_document=(n>0).then(||int(documents,[n],device));
        result
    }
}

impl EnergyGuidance {
    fn compatibility(&self) -> Tensor<2> {
        let w = self.interaction.weight.val().cast(DType::F32);
        (w.clone() + w.transpose()).mul_scalar(0.5)
    }

    /// One energy per nonempty candidate document, in `topology.documents` order. These are sums,
    /// not means: every real local term and every unique graph edge contributes exactly once.
    pub fn forward(&self, context: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology) -> Tensor<1> {
        let [b, m, r] = z.dims();
        assert_eq!([b, m], [topology.batch, topology.slots]);
        let device = z.device();
        let z = z.cast(DType::F32).reshape([b * m, r]);
        let local = self.local.forward(context.cast(DType::F32)).reshape([b * m, r]);
        let terms = (local * z.clone()).sum_dim(1).reshape([b * m]).select(0, topology.real.clone());
        let mut result = Tensor::<1>::zeros([topology.documents.len()], &device)
            .select_assign(0, topology.document.clone(), terms, IndexingUpdateOp::Add);
        if let (Some(left), Some(right), Some(doc)) = (&topology.left, &topology.right, &topology.edge_document) {
            let terms = (z.clone().select(0, left.clone()).matmul(self.compatibility())
                * z.select(0, right.clone())).sum_dim(1).squeeze_dim::<1>(1);
            result = result.select_assign(0, doc.clone(), terms, IndexingUpdateOp::Add);
        }
        result
    }

    /// Exact analytic derivative of the factorized energy w.r.t. the unconstrained soft labels.
    /// No gradient through an argmax, no nested backward, and no document-sized dense adjacency.
    pub fn gradient(&self, context: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology) -> Tensor<3> {
        let [b, m, r] = z.dims();
        assert_eq!([b, m], [topology.batch, topology.slots]);
        let z = z.cast(DType::F32).reshape([b * m, r]);
        let mut gradient = self.local.forward(context.cast(DType::F32)).reshape([b * m, r]);
        if let (Some(left), Some(right)) = (&topology.left, &topology.right) {
            let w = self.compatibility();
            gradient = gradient.select_assign(0, left.clone(), z.clone().select(0, right.clone()).matmul(w.clone()), IndexingUpdateOp::Add);
            gradient = gradient.select_assign(0, right.clone(), z.select(0, left.clone()).matmul(w), IndexingUpdateOp::Add);
        }
        (gradient * topology.valid.clone()).reshape([b, m, r])
    }

    /// Proposed approximate correction, disabled by the caller by default. Feed the returned
    /// posterior into the usual partial-progress blend, not a second softmax.
    pub fn correct_logits(&self, context: Tensor<3>, z: Tensor<3>, logits: Tensor<3>, topology: &EnergyTopology, lambda: f64) -> Tensor<3> {
        assert!(lambda.is_finite() && lambda >= 0.0);
        softmax(logits.cast(DType::F32) - self.gradient(context, z, topology).mul_scalar(lambda), 2)
    }

    /// Lowest-energy candidate independently for each packed document. Candidate graphs must
    /// already be finished; generating them does not touch source tokens or entity identities.
    pub fn rerank(&self, context: Tensor<3>, candidates: &[Tensor<3>], topology: &EnergyTopology) -> Vec<usize> {
        assert!((2..=8).contains(&candidates.len()), "reranking requires 2–8 graphs");
        let scores: Vec<Vec<f32>> = candidates.iter().map(|z| self.forward(context.clone(), z.clone(), topology)
            .to_data().try_to_vec_as::<f32>().expect("FP32 graph energies")).collect();
        (0..topology.documents.len()).map(|d| (0..scores.len())
            .min_by(|&a, &b| scores[a][d].total_cmp(&scores[b][d])).unwrap()).collect()
    }

    pub fn forward_with_factors(&self, context: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology, factors: &SoftConstraintFactors) -> Tensor<1> {
        self.forward(context, z.clone(), topology) + factors.energy(z, self.rule_weights.val())
    }

    pub fn gradient_with_factors(&self, context: Tensor<3>, z: Tensor<3>, topology: &EnergyTopology, factors: &SoftConstraintFactors) -> Tensor<3> {
        self.gradient(context, z.clone(), topology) + factors.gradient(z, self.rule_weights.val())
    }
}

/// A polynomial feature of a nonmandatory rule: Z[left], or Z[left]·Z[right].
/// Indices address the flattened [B,M,R] label tensor; document addresses topology.documents.
#[derive(Clone, Copy, Debug)]
pub struct SoftFactor {
    pub document: usize,
    pub left: usize,
    pub right: Option<usize>,
    pub feature: usize,
}

#[derive(Clone, Debug)]
struct FactorGroup {
    document: Tensor<1, Int>,
    left: Tensor<1, Int>,
    right: Option<Tensor<1, Int>>,
    feature: Tensor<1, Int>,
}

#[derive(Clone, Debug)]
pub struct SoftConstraintFactors {
    groups: Vec<FactorGroup>,
    documents: usize,
    variables: usize,
}

impl SoftConstraintFactors {
    pub fn new(terms: &[SoftFactor], documents: usize, variables: usize, device: &Device) -> Self {
        let mut groups = Vec::new();
        for quadratic in [false, true] {
            let terms: Vec<_> = terms.iter().filter(|t| t.right.is_some() == quadratic).collect();
            if terms.is_empty() { continue; }
            assert!(terms.iter().all(|t| t.document < documents && t.left < variables && t.right.is_none_or(|i| i < variables) && t.feature < 4));
            let n = terms.len();
            groups.push(FactorGroup {
                document: int(terms.iter().map(|t| t.document as i32).collect(), [n], device),
                left: int(terms.iter().map(|t| t.left as i32).collect(), [n], device),
                right: quadratic.then(|| int(terms.iter().map(|t| t.right.unwrap() as i32).collect(), [n], device)),
                feature: int(terms.iter().map(|t| t.feature as i32).collect(), [n], device),
            });
        }
        Self { groups, documents, variables }
    }

    pub fn energy(&self, z: Tensor<3>, weights: Tensor<1>) -> Tensor<1> {
        let device = z.device();
        let z = z.reshape([self.variables]);
        let mut result = Tensor::zeros([self.documents], &device);
        for group in &self.groups {
            let mut term = z.clone().select(0, group.left.clone()) * weights.clone().select(0, group.feature.clone());
            if let Some(right) = &group.right { term = term * z.clone().select(0, right.clone()); }
            result = result.select_assign(0, group.document.clone(), term, IndexingUpdateOp::Add);
        }
        result
    }

    pub fn gradient(&self, z: Tensor<3>, weights: Tensor<1>) -> Tensor<3> {
        let shape = z.dims();
        let device = z.device();
        let z = z.reshape([self.variables]);
        let mut result = Tensor::zeros([self.variables], &device);
        for group in &self.groups {
            let weight = weights.clone().select(0, group.feature.clone());
            let mut left = weight.clone();
            if let Some(right) = &group.right {
                left = left * z.clone().select(0, right.clone());
                let derivative = weight * z.clone().select(0, group.left.clone());
                result = result.select_assign(0, right.clone(), derivative, IndexingUpdateOp::Add);
            }
            result = result.select_assign(0, group.left.clone(), left, IndexingUpdateOp::Add);
        }
        result.reshape(shape)
    }
}

/// Stable softplus(m + E_gold - E_neg), with a document mask for graphs where a genuinely
/// different supervised corruption exists. Unknown silver/rated-candidate gaps have weight zero.
pub fn energy_rank_loss(gold: Tensor<1>, negative: Tensor<1>, eligible: Tensor<1>, margin: f64) -> Tensor<1> {
    assert!(margin.is_finite() && margin >= 0.0);
    let denominator = eligible.clone().sum().clamp_min(1.0);
    (softplus(gold - negative + margin, 1.0) * eligible).sum() / denominator
}

/// Replace one eligible slot per document by a model-plausible non-gold label. Uniform label-set
/// targets are preserved elsewhere and all gold alternatives are excluded from negative sampling.
/// `known[flat]` must be false for every unannotated silver pair and unrated WebRED candidate.
/// Returns the corrupted distribution and one rank-loss eligibility value per topology document.
pub fn corrupt_plausible_graph<R: Rng + ?Sized>(plan: &SlotPlan, gold: &[f32], proposal: &[f32], known: &[bool], labels: usize, rng: &mut R) -> (Vec<f32>, Vec<f32>) {
    let n = plan.batch() * plan.slots_per_row();
    assert_eq!(gold.len(), n * labels);
    assert_eq!(proposal.len(), gold.len());
    assert_eq!(known.len(), n);
    let mut output = gold.to_vec();
    let mut eligible = Vec::new();
    for (row, slots) in plan.rows().iter().enumerate() {
        let mut start = 0;
        while start < slots.len() {
            let document = slots[start].document;
            let end = slots[start..].iter().position(|s| s.document != document).map_or(slots.len(), |i| start + i);
            let choices: Vec<_> = (start..end).filter(|&k| {
                let flat = row * plan.slots_per_row() + k;
                known[flat] && gold[flat * labels..(flat + 1) * labels].iter().any(|&x| x > 0.0)
                    && gold[flat * labels..(flat + 1) * labels].iter().any(|&x| x == 0.0)
            }).collect();
            if choices.is_empty() { eligible.push(0.0); }
            else {
                eligible.push(1.0);
                let flat = row * plan.slots_per_row() + choices[rng.random_range(0..choices.len())];
                let base = flat * labels;
                let allowed: Vec<_> = (0..labels).filter(|&r| gold[base + r] == 0.0).collect();
                let weights: Vec<_> = allowed.iter().map(|&r| proposal[base + r].max(0.0) as f64).collect();
                let total: f64 = weights.iter().sum();
                let label = if total > 0.0 && total.is_finite() {
                    let draw = rng.random::<f64>() * total;
                    let mut sum = 0.0;
                    allowed[weights.iter().position(|w| { sum += w; sum > draw }).unwrap_or(allowed.len() - 1)]
                } else { allowed[rng.random_range(0..allowed.len())] };
                output[base..base + labels].fill(0.0);
                output[base + label] = 1.0;
            }
            start = end;
        }
    }
    (output, eligible)
}
