# True soft diffusion — implemented and deployed on 2026-11-16

## 1. Decision, evidence words and scope

**READ FROM A SOURCE — historical design authorization, owner2026-11-15:** “this repo as i said before should do true diffusion, investigaet what you must change. the steps should be around 10 to 12”; “I dont care the lenghts you are goind to go”; after the investigation, “ok design to make it TRUE soft diffusion NOW”. The original heading was “approved for design by the owner on 2026-11-15; not implemented”; its design-only scope remains historical, not the current implementation instruction.

**READ FROM A SOURCE — implementation authorization, owner2026-11-15:** “ok implement the diffusion”. Implement the complete design, callers, migration, metrics and focused real runtime checks. The original no-deployment/no-long-training limit was current on that date; the later conditional authorization below supersedes it, not the verification requirements.

**READ FROM A SOURCE — corrected baseline identity:** Absolute immutable-object reads establish that both e5afc725 and design HEADed01798 use config blob `328ad91fe469de5b6d42da0aae29a67f73bd841c`: native-v9 encoder640/head512, with existing capacity conversion code. The frozen saved source and checkpoint manifest also identify v9. Any earlier v8/512 source-geometry assumption was stale. This diffusion implementation preserves the actual committed capacity and performs no capacity expansion; conversion admits only verified source identities and matching retained tensor shapes. Incompatible older geometry requires its separate existing conversion or a clear rejection, never silent expansion.

**READ FROM A SOURCE — current finite device RNG adaptation:** Portable Cube kernels use exact open23-bit midpoint scaling and the versioned f32 Box–Muller-v2 approximation described in §13: sign-preserving near-one logarithm, signed cosine angle and ordered legal-coordinate centering. The CPU oracle shares the source expression; native transcendental results need not be bitwise equal across devices. This avoids shader f64 and uses the same kernel source on Vulkan/CUDA. The declared real-Gaussian process remains the ideal target; finite approximation/error budgets are explicit, with no endpoint clamp, probability floor or redraw.

**READ FROM A SOURCE — deployment authorization, exact owner words2026-11-16:** “afk, so deploy after the implementation”; later, “dont forget we run the remote spakr gpu”; after the measured harmful-refinement result was disclosed, “deploy it”.

**READ FROM A SOURCE — assistant implementation/verification procedure, not additional owner quotations:** Spark GB10 CUDA is the acceptance target. Local Vulkan was an implementation feedback choice, never an owner requirement or substitute for CUDA. The compatible nineteen-case device evidence, both native cases, authentic historical-model update/resume and latest-production public conversion/update/saved resume/twelve-call extraction/native54 D9 must pass on CUDA alongside compatible required CPU evidence; H037 additionally verifies the intrinsic optimizer's affected paths. Build committed release/test source outside the GPU lock; use a clean saved pause for the current required sequence and migrate only to a new destination. A failure/interruption restores the unchanged original service/timers; focused PASS alone never admits cutover. H034/H035 and their prospective independently approved Spark amendments record implementation admission, never quality SURVIVES. H037 retains unchanged executions only with exact source/evidence proof. No vendor WGPU patch is part of diffusion.

**READ FROM A SOURCE — subsequent immediate-deployment instruction:** After harmful paired refinement results were disclosed, the owner said “deploy it” and then asked “then why aren't you doing it yet ?”. The assistant's additional wait for a fresh native54 evaluation was superseded: deploy the already migrated, actually updated/resumed/extracted source7923 candidate immediately. Its running evaluation was stopped safely and recorded CANCELLED, not PASS. This changes no model, objective, support, evaluator or normal validation cadence; completed correctness checks and historical negative quality evidence remain recorded. The owner also said “no need further test, 12 is enought”; no step-budget experiment or retuning is performed.

**MEASURED — evidence separation:** H034 completed29CPU/19CUDA/2native/3public paths, including CUDA padding; the earlier Vulkan staging-write defect remains backend-specific negative evidence. H037 completed30CPU/13CUDA/2native/1authentic, three public executable types in five invocations, and fresh-source conversion/two actual updates including saved resume/twelve-call extraction. Exact unchanged-source proofs retain prior executions under their original identities; these are not fresh reruns. `experiments/results/H037-operational-admission.json` records PASS for completed correctness/continuation under the immediate-deployment instruction, no quality verdict. The source7923 native54 attempt is CANCELLED, not PASS; the completed7905 report remains harmful-refinement evidence.

**READ FROM A SOURCE — H037 eligibility correction, not a model or quality change:** The first actual latest-candidate report evaluated54/54 proposed documents, but only42/54 provided documents; twelve supplied mention inputs already fail the unchanged unique-cluster diagnostic adapter. The original strict provided54 admission failed and remains recorded. `experiments/results/H037-native-eligibility-amendment.json` and its independent review require exactly54 proposed and the exact42 eligible provided records, preserving all twelve hash-bound skip identities,53/41 document clusters and each evaluated row's calls1–12/fixed targets. No claim of execution on excluded inputs, no unique-cluster invention, no evaluator/task change and no quality SURVIVES follow. A stale7905 candidate is not deployable; continuation uses then-current original state.


**READ FROM A SOURCE — rollback decision, owner2026-11-16:** “rollback path should be only the commit differential”. Rollback is only reverting the diffusion range from base `e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d` through the exact deployed tip recorded in the deployment receipt, rebuilding and using the unchanged existing pre-migration checkpoint. No additional rollback bundle, old unit/config/directory copy, flag, compatibility shim or dormant old implementation is created. Migration never mutates source/latest; old checkpoints and the ignored historical verification copy are retained. Deployment notes/report record the exact deployed tip and revert range after that tip is selected.

**PROVEN — §§3–6 and H033:** Choose one design: a Markov Gaussian process on centered coordinates of the legal annotation simplex, an information-free terminal erasure, a whole-document clean-joint posterior mixture reverse, and direct-corruption clean-joint negative log likelihood with the exact time weight. Twelve reverse transitions require twelve denoiser calls: eleven continuous bridges and one discrete clean reconstruction. Ten uses the same formula with only the compile-time constant changed and retraining.

**READ FROM A SOURCE — historical pinned implementation:** `docs/references/soft_diffusion.md` D1–D10 and S0/S1/S2 remain binding. Commit `e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d`, not the older conditional-span checkout, is the historical comparison: its `crates/dre-relations/src/triplet_head.rs:26–28` has K=4, draws=40 and document states=16; `:55–57` has four EMPTY-depth biases. These are superseded source facts, not the current implementation. Existing mathematical-reference evidence is not evidence that a trained model has improved.

**READ FROM A SOURCE:** Evidence words apply to the paragraph or table row they introduce. PROVEN means the displayed derivation plus the identified numerical check establish the stated mathematical or finite-reference result, not universal correctness of future code. READ FROM A SOURCE identifies owner words, paper sections or code locations. MEASURED identifies saved observations or this CPU run. GUESS identifies an engineering choice, forecast or untested empirical statement. Definitions specify the proposed design; they do not assert that production implements it.

## 2. Why this design, not categorical remasking

**READ FROM A SOURCE:** S1 §2.1 Eq.(2) uses an absorbing categorical corruption and its posterior; §3.1–3.3 and Algorithm 1 add detached soft feedback at retained masks. [ReMDM §3.1 Eqs.(5–7)](https://arxiv.org/html/2503.00307v4#S3.SS1) changes the coupling to allow remasking while retaining categorical masked marginals. S1's IBM code is pinned at `8c3ec65872f6943ad366ffac877a0d6d8cffe29e`, `language/algo.py:159–344` and `language/transparency_head.py:56–153`. Neither a soft embedding at a masked position nor remasking eliminates the underlying discrete revealed-versus-masked state.

**PROVEN — state definitions and D2:** A literal categorical-mask/ReMDM state still carries a binary masked/revealed distinction, and a revealed categorical observation is not a full-support distribution. Remasking repairs absorbing commitment but not the words “Soft state, no binary mask” or “no binary masking, progressive soft”. Replacing its observation by soft feedback changes the process and needs a new posterior/objective derivation. Therefore it is not the selected contract-preserving design. Gaussian log-simplex observations below need no D-property exception; the Approved deviations table remains unchanged.

## 3. Clean space, source legality and supplied information

**READ FROM A SOURCE:** The five variables are relation and four endpoints. `field_state.rs:66–76` enumerates each document's legal token/byte addresses and positive NONE. `pointer.rs:24–29,105–107,257–277` defines UTF-8-legal offsets and raw addresses. The circuit's simultaneous document event integrates absent slots (`joint_circuit.rs:1760–1783,1799–1857`); its shared-root draw is documented at `:2384–2454`. Positive-conditioned proposals explicitly differ from full-joint draws (`:2457–2463`).

**PROVEN — definition:** For each document construct a sorted unique list of raw UTF-8 boundaries represented by at least one legal token/byte address; add positive NONE and inactive \(\bot\) to each endpoint support. Keep a separate map from every legal address to its raw boundary and all reverse aliases. Relations include EMPTY. The clean space is the canonical pushforward of the entire normalized circuit assignment law: EMPTY maps all four endpoints to \(\bot\); positive relations retain all endpoint outcomes, including NONE and combinations that do not form an emitted span. Do not reject such assignments in reverse or completion sampling. Output-span validity is a separate deterministic output rule, not an unrecorded normalization of the reverse law. Summing aliases, including the endpoints integrated under EMPTY, defines the canonical probability \(P_\theta(X)\).

**PROVEN — definition:** A truly supplied slot field is exact information \(C\), is never noised, has visibility one, and is a hard condition of every circuit and completion draw. A supplied *inventory* of candidate entity spans is instead a restriction on the circuit's legal domain, not an assertion that every slot has a positive endpoint. A genuinely fixed active endpoint is incompatible with canonical EMPTY; conditioning excludes that EMPTY outcome. Inconsistent supplied information, including supplied EMPTY with a supplied active endpoint, is an error before sampling, never overwritten by an EMPTY draw.

**PROVEN — completion measure:** Raw aliases are not additional clean labels. For two equiprobable encodings of one canonical outcome, canonical probability is one and its entropy is zero, not \(\log2\). Every entropy and clean likelihood below uses canonical probabilities, computed by alias sums. This also applies to \(\log r\) in §6.

## 4. Forward law and the final constants

### 4.1 Centered Gaussian Markov process

**PROVEN — definition and derivation:** For a free support of size \(n>1\), let
\[
P_n=I-\mathbf1\mathbf1^T/n,\quad \mu_x=e_x-\mathbf1/n,\quad
Y_0=\mu_x.
\]
For \(0\le s<t<K\), choose decreasing positive \(a_{n,j}\), set \(\sigma_{n,j}^2=1-a_{n,j}^2\), and use the Markov transition
\[
q(Y_t\mid Y_s)=\mathcal N((a_t/a_s)Y_s,[1-(a_t/a_s)^2]P_n).
\]
Independent Gaussian increments compose because \(r_{ut}r_{su}=r_{st}\) and \(r_{ut}^2(1-r_{su}^2)+(1-r_{ut}^2)=1-r_{st}^2\). Consequently
\[
q_j(Y_j\mid x)=\mathcal N(a_j\mu_x,\sigma_j^2P_n).
\]
All densities are on the centered subspace with its ordinary \(n-1\) dimensional measure, not a nonsingular density in \(\mathbb R^n\). Fields have independent forward noises conditional on the whole clean document, not independent clean labels. For n=1, the centered space is zero dimensional and its unique state has probability one.

**PROVEN — terminal law:** The final forward transition sends every free field to the deterministic erasure atom H, represented to the denoiser by uniform legal probabilities and visibility zero. Thus \(q(S_K\mid X,C)=\delta_H\), the prior is \(p(S_K\mid C)=\delta_H\), its KL term is zero, and \(I(X;S_K\mid C)=0\). The supplied information C and the immutable source are conditions, not information secretly carried by a free terminal field. H is not a binary revealed/masked flag for individual values: all free fields begin there, and every finite noisy state is continuous and full-support.

### 4.2 Support-calibrated grid, not a guessed cosine or temperature

**PROVEN — identifiability analysis:** Write \(\lambda=a/\sigma\). Under a uniform prior for one field, the observation gives
\[
\Pr(X=v\mid Y)=\operatorname{softmax}_v(aY/\sigma^2),
\]
because all \(\|\mu_v\|\) are equal. Its MAP accuracy is
\[
I_n(\lambda)=\int_{-\infty}^{\infty}\phi(g)\Phi(g+\lambda)^{n-1}\,dg.
\]
Centering subtracts a common noise mean and does not affect argmax. For n>1 the integrand proves continuity and strict increase from \(I_n(0)=1/n\) to one. The maximum of n−1 normal distractors grows roughly as \(\sqrt{2\log n}\); a support-independent λ therefore places different n at different identification levels. The formula, not that asymptotic estimate, chooses our grid. A nonuniform document prior or joint dependence changes actual accuracy; this is a calibrated observation-channel statistic, not a promised model accuracy.

**PROVEN — selected constants:** Set the latent scale \(c_n=1\): scale is a coordinate convention once a/σ is selected. Set K=12. For each support n>1 and j=1,…,K−1 solve the unique equation
\[
I_n(\lambda_{n,j})=\frac1n+(1-\frac1n)\frac{K-j}{K},\qquad
\sigma_{n,j}^2=\frac1{1+\lambda_{n,j}^2},\quad
 a_{n,j}=\frac{\lambda_{n,j}}{\sqrt{1+\lambda_{n,j}^2}}.
\]
Use a0=1 and terminal H at K. Store σ² from the reciprocal, not subtracting nearly equal rounded numbers. The full numeric rows for K12 and K10 are in `experiments/results/H033-reference-checks.json` under `schedules.records`. The normative grid is this equation; its recomputed transitions are §5, not an old fixed update repeated more often. Cache one f64 grid per (n,K); the reference supplies deterministic CDF, quadrature and bisection routines. Require inversion residual ≤2e−6 and hash the resulting grid/solver identity in model metadata. n=1 requires no solver and no noise.

**PROVEN — reason for twelve:** The normalized excess MAP accuracies are exactly 11/12,10/12,…,1/12 for K12 and 9/10,8/10,…,1/10 for K10; clean and H complete the endpoints one and zero. Any monotone K-interval grid with these endpoints has a largest normalized accuracy jump at least 1/K; this equal-spacing grid attains that minimum. Twelve has 0.08333 maximum jump versus ten's 0.1. This justifies twelve as the finest allowed observation-channel resolution, not as a measured extraction-quality optimum. **GUESS:** the extra two calls repay their cost on this task; D10 must settle that before deployment. A K change regenerates the same grid and draw-count formula and requires retraining, not a new execution path.

**MEASURED — reference grids, rounded only for display:** The following lists a² at j=0…K, writing H instead of the terminal zero because it is an erasure atom, not a finite Gaussian observation. Use the full-precision artifact/defining equation for transitions.

| K | n | a² grid |
|---|---:|---|
| 12 | 638 | 1,.954606,.944833,.936013,.927035,.917274,.906102,.892641,.875408,.851424,.813195,.732177,H |
| 10 | 638 | 1,.952466,.941275,.930687,.919317,.906102,.889561,.866883,.831103,.755677,H |
| 12 | 16000 | 1,.966970,.961148,.956099,.951134,.945908,.940121,.933386,.925089,.914045,.897384,.864609,H |
| 10 | 16000 | 1,.965673,.959089,.953134,.946988,.940121,.931878,.921102,.905063,.873853,H |

### 4.3 Saved support evidence and its limits

**MEASURED — saved files read only:** `dgx-christos:/home/christos/dre-scratch/visualization-build-e5afc725-20261115/diagnostics/actual.trace.json`, SHA256 `121cc3f0f958ab96ad6854e63957757ce82b4725cad8210e7b4023e70ece60a8`, contains 638 relation entries, 256 slots, token width12, byte classes6 and four calls. Its `/source_text` has 32 ASCII bytes including its final newline, and `/tokens` covers [0,32]. The canonical endpoint support for this source is 35: 33 boundaries plus NONE and inactive; token/byte aliases are not extra values.

**MEASURED — saved population:** The fixed scheduled report `/home/christos/dre-scratch/refinement-training-exposure-20261112/scheduled40doc/boundary-6480/report.json`, SHA256 `7cee3ff680250280de010ad19e2f3d407f54c1d56c3319b7684e0e34dd442a9d`, has 40 documents and recorded token counts193…607. Its cohort pins `/home/christos/data/dre/relations/prepared/redocred/en/validation.jsonl`, SHA256 `226982f6ee908615c67703727d391fec55248f8093ca87808f1cc97e1980412d`. Reading that saved source gives497 rows; character counts imply endpoint-support ceilings611…2668 (characters+one boundary+two symbols). Maximum is `Faliero coup`, line388, raw-line SHA256 `7a37f8218385d702ad9ca490b39ed28c076ab19d7947c7bfbd7a3a0e67882875`, 2665 ASCII characters. In the saved40 the largest ceiling is2333 (`Admission to the Union`, line425). These are rigorous source-size ceilings, not measured token-alias support counts or a production-wide maximum. CPU fixtures include n35,638,2668 and16000; 16000 covers the requested large-support range, without pretending the saved run proves a global maximum.

## 5. Exact reverse and soft observation

### 5.1 Gaussian bridge and joint mixture

**PROVEN — Gaussian conditioning:** For \(0<s<t<K\), \(r=a_t/a_s\), conditional covariance \(\operatorname{Cov}(Y_s,Y_t\mid x)=r\sigma_s^2P_n\) gives
\[
q(Y_s\mid Y_t,x)=\mathcal N(AY_t+B\mu_x,VP_n),
\quad A=\frac{r\sigma_s^2}{\sigma_t^2},\quad
B=\frac{a_s(1-r^2)}{\sigma_t^2},\quad
V=\frac{\sigma_s^2(1-r^2)}{\sigma_t^2}.
\]
At H, \(A=0,B=a_s,V=\sigma_s^2\); at s=0 the bridge is the discrete point mass on x, not a Gaussian division by zero. At n=1 it is the unique zero-dimensional point. Conditioning and integrating an intermediate Gaussian proves adjacent bridge composition equals the skipped bridge. Per-field times are valid: use that field's a,σ at its two actual indices; the joint product is conditional on one clean X. No common a across support sizes is assumed.

**READ FROM A SOURCE:** This is the centered-subspace counterpart of [DDPM §2, Eqs.(4),(6),(7)](https://arxiv.org/html/2006.11239#S2); the finite-grid transition must be recomputed, as emphasized for respaced schedules in [Nichol–Dhariwal §4, Eq.(19)](https://arxiv.org/html/2102.09672#S4).

**PROVEN — model definition:** Let \(P_\theta(X\mid S_j,d,C)\) be the freshly normalized full document circuit, including its shared document latent summed out. Define
\[
p_\theta(S_{j-1}\mid S_j,d,C)=
\sum_X P_\theta(X\mid S_j,d,C)\prod_{f\text{ free}}q(S_{j-1,f}\mid S_{j,f},X_f).
\]
Draw one document root, then all slot paths/fields conditional on that root, including EMPTY; draw conditional bytes without output rejection; map aliases to canonical X. Then draw independent Gaussian bridges given this ONE X. This is an exact sample of the defined mixture in real arithmetic. Separate field/slot marginals cannot replace the joint draw.

**PROVEN — reversal theorem:** If \(P_\theta(X\mid S_j,d,C)=q_{data}(X\mid S_j,d,C)\), total probability makes this mixture exactly \(q_{data}(S_{j-1}\mid S_j,d,C)\). Starting from the correct H prior, induction yields the entire reversed forward joint law, including clean X at j=0. Therefore either finite grid, ten or twelve, exactly recovers the conditional data distribution with a perfect denoiser. This is distribution recovery, not recovery of a particular annotation from an independent H sample. Finite circuits, optimization and finite-machine sampling remain approximations; exact circuit queries do not prove the learned posterior is the data posterior.

### 5.2 Full-support state, invertibility and numerical representation

**PROVEN — selected mapping:** At every finite denoiser time j≥1 use
\[
\log Z_v=\frac{a_j}{\sigma_j^2}Y_v-
\operatorname{LSE}(a_jY/\sigma_j^2),\quad
Y=\frac{\sigma_j^2}{a_j}\bigl(\log Z-\operatorname{mean}\log Z\bigr).
\]
All finite Y have strictly positive legal Z in real arithmetic. Substitution proves both inverse identities on the centered subspace. Z encodes a noisy observation; it coincides with a single-field uniform-prior posterior but is NOT generally the model's clean joint marginal. No guessed temperature remains: the multiplier is the observation likelihood coefficient a/σ². H is uniform with ρ0; supplied fields are exact one-hot with ρ1; n1 is Z1 and needs no inverse division.

**GUESS — visibility choice:** For free finite fields let \(\rho_f=((K-j_f)/K)\,s\,\operatorname{sigmoid}(a_c(\max Z_f-b))\), with learned s∈[0,1], a_c≥0, b∈[0,1], initialized to s=.9,a_c=8,b=.5 and shared relation/endpoint families. This keeps the current interpretable gate while adding known schedule progress. It can fall when confidence falls; it is not the Gaussian variance or a categorical reveal probability. Cheapest settling measurement: log per-field visibility/error/recovery by support and time on the frozen development cohort, compared with schedule-only gating after the first trained probe.

**PROVEN — numerical scope:** Centered Y is the master state; finite log Z is the canonical distribution representation. Keep all legal entries, no floor, clipping, top-k or “already settled” deletion. Use f64 schedule constants and stable logsumexp; compute query expectations with the usual max-subtracted exponentials, but never reconstruct Y from exponentiated f32 probabilities. Such exponentials can underflow; that is loss in an embedding reduction, not deletion from the master distribution or permission to remove a circuit value. Do not use probability-zero tests on those temporary query weights to change supports. Keep finite circuit log potentials and exact legal-domain masks distinct.

**PROVEN — limitation:** A real Gaussian has unbounded support, so no finite f32 implementation has a uniform exactness or finite-value theorem over all real draws. The reference reports its finite RNG domain, Box–Muller transform, f32 operation order, roundtrip errors and temporary exponent underflows. The eventual implementation must report overflow/nonfinite events as errors, not silently redraw, clamp or floor them. A 32-bit open-uniform Box–Muller generator is a finite approximation to Gaussian sampling; the mathematical theorem is about real Gaussians. These qualifications do not change the declared theoretical process.

## 6. Objective: the diffusion bound, its gap, and partial observations

### 6.1 Complete data: verified director hypothesis

**PROVEN — negative ELBO:** With generative prior H and the reverse above, Jensen applied to the forward trajectory gives
\[
-\log p_\theta(X\mid d,C)\le \mathcal L_{VLB}(X)
=\mathbb E_{q_1}[-\log P_\theta(X\mid S_1,d,C)]
+\sum_{j=2}^K\mathbb E_{q_j}\mathrm{KL}\!\left(q(S_{j-1}\mid S_j,X)\Vert p_\theta(S_{j-1}\mid S_j)\right).
\]
The terminal prior term is zero; j=1 is reconstruction because its clean-conditioned bridge is δX. For each j≥2, the mixture density is at least \(P_\theta(X\mid S_j)q(S_{j-1}\mid S_j,X)\), hence pointwise log-ratio integration gives
\[
\mathrm{KL}(q_X\Vert\textstyle\sum_z P_\theta(z\mid S_j)q_z)
\le-\log P_\theta(X\mid S_j).
\]
This proves the director's inequality, including whole-document X and shared root: component domination makes no independence assumption about Pθ. Summing the forward-noise expectations yields
\[
-\log p_\theta(X)\le\mathcal L_{VLB}(X)\le
\mathcal C(X):=\sum_{j=1}^K\mathbb E_{q_j}[-\log P_\theta(X\mid S_j)].
\]
Uniform j with weight K is an unbiased estimator of C. Weight1 gives C/K, not the unscaled likelihood upper bound. A particular noisy sample is not itself a likelihood bound. Do not carry over target-count normalization or 1/t weights; use the mean of document sums across the logical batch.

**PROVEN — why train clean NLL:** At a fixed j under the true complete-data law, expected clean NLL equals conditional entropy plus \(\mathbb E_{S_j}\mathrm{KL}(q_{data}(X\mid S_j)\Vert P_\theta(X\mid S_j))\). Thus its population optimum is the true clean posterior when the model can represent it. This does not prove finite-capacity learning, SGD convergence, usefulness, or posterior identification from arbitrary incomplete labels. Added own-exposure terms may change the total objective's optimum; they are not silently part of this consistency theorem.

### 6.2 Closed-form tighter diagnostic; do not train it instead

**PROVEN — Gaussian component penalty:** For equal-covariance bridge components,
\[
D_{xz}=\mathrm{KL}(q_x\Vert q_z)=
\sum_f d_{f,j}\mathbf1[x_f\ne z_f],\quad d_{f,j}=B_f^2/V_f,
\]
using \(\|\mu_x-\mu_z\|^2=2\) for distinct values. At H, d=λ² at the destination; singleton d=0. Convexity of logsumexp gives
\[
\mathrm{KL}(q_x\Vert\sum_zp_zq_z)
\le U_j(x):=-\log\sum_zp_z e^{-D_{xz}}
\le-\log p_x.
\]
At reconstruction U1 is clean NLL. The middle expression is a tighter closed-form *prediction-dependent* replacement for a step loss, obtainable through one circuit weighted partition with mismatch factors. It is not a universal scalar schedule weight times clean NLL, and no such scalar equality to the Gaussian-mixture KL is asserted. The exact KL of overlapping Gaussian mixtures generally still requires integration. The gap is explicitly reported by the CPU examples.

**PROVEN — repaired failed approach:** U is NOT a proper clean-posterior score. With binary posterior π and c=e^(−d), its minimizer is \(p^*=\operatorname{clip}_{[0,1]}[(\pi-(1-\pi)c)/(1-c)]\), generally not π. Therefore the final training objective remains the proper clean NLL sum C; U is reported only to quantify looseness, never substituted for C. This repair follows the independent critic's technical objection, not a hidden failed check.

**PROVEN — a tighter scalar weighting is available:** Let \(D_{\max,j}=\sum_{f:n_f>1}d_{f,j}\) and \(w_j=2\Phi(\sqrt{D_{\max,j}/2})-1\) for j≥2, with w1=1. Equal-covariance Gaussian components have total variation \(2\Phi(\sqrt{D_{xz}/2})-1\le w_j\). Write the non-x mixture as R and let δ=TV(qx,R). Decompose qx and R into their common density of mass1−δ and their two residual densities of massδ. Joint convexity of KL then gives \(\mathrm{KL}(q_x\Vert p_xq_x+(1-p_x)R)\le\delta(-\log p_x)\le w_j(-\log p_x)\). Thus a scalar-weighted clean-NLL sum is another valid upper bound, and preserves proper posterior scoring when its weights are positive. It is often effectively weight1 for a whole document because Dmax adds over every free field/slot; it is not an equality to the ELBO. The final objective deliberately retains unit per-step weights for uniform posterior supervision and simpler accounting; CPU rows report this scalar upper bound as well as U. For a singleton-only document all losses are zero. If the scalar alternative is ever selected, numerical weights must round conservatively upward, and its different noise emphasis requires registration rather than a silent substitution.

### 6.3 Partial labels: completion and entropy, not a false event-NLL theorem

**PROVEN — observed-data bound:** Let A be the observed document event conditional on source and genuine supplied constraints C. Unknown slots/fields impose no restrictions; only exhaustive known spare slots may impose EMPTY. Gold-to-slot matching selects one fixed event B⊆A before corruption; use B consistently and name it, not a changing best-slot union. For any normalized completion distribution r on canonical X supported inside B,
\[
-\log p_\theta(A\mid C)\le-\log p_\theta(B\mid C)
\le\mathbb E_{X\sim r}[ -\log p_\theta(X\mid C)+\log r(X)]
\le\mathbb E_r[\mathcal L_{VLB}(X)+\log r(X)]
\le\mathbb E_r[\mathcal C(X)+\log r(X)].
\]
The first variational gap is \(\mathrm{KL}(r\Vert p_\theta(X\mid B,C))\) for B. Thus unknowns are genuinely integrated by an expectation, not assigned fabricated labels or EMPTY. Completion entropy MUST use canonical raw-boundary pushforward probabilities, not sampled encoding or sampled circuit-root path probabilities. The bound is on the matched observation event, and is also an upper bound on the larger annotation event's negative log likelihood; it is not its exact permutation-marginal likelihood.

**PROVEN — implementable frozen completion law:** Before the update, use the detached all-hidden circuit \(r(X)=P_{\bar\theta}(X\mid H,d,C,B)\). Draw its root after multiplying all observed-slot event masses, then all slots conditional on this same root and each slot's union event. Compute \(\log r(X)=\log P_{\bar\theta}(X\mid H,d,C)-\log P_{\bar\theta}(B\mid H,d,C)\) by exact canonical document events. Unknown slots are integrated in the denominator and sampled in the numerator; complete annotation alternatives are sampled jointly, not fieldwise. The completion law is frozen for the attached θ gradient. Refreshing it at each update defines an alternating variational surrogate; no theorem says the refresh minimizes the surrogate or makes optimization monotone.

**PROVEN — limit of naive partial-event loss:** In general, replacing complete NLL by \(-\log P_\theta(B\mid S_j)\) and omitting completion entropy is NOT the derived full-state diffusion bound: components corresponding to different unknown clean values have different bridges. The partial CPU fixture exhibits the missing-component issue. Keep the observed-event NLL as an additional own-exposure term only. Arbitrary missing labels do not identify the complete clean data law without further assumptions or complete-data evidence.

### 6.4 Proposed H042 completion update — not implemented or admitted

The owner selected surrogate-directed completion together with genuine checked-negative conditioning. This replaces automatic refresh from the current all-hidden conditional; it does not replace complete clean CE, remove free fields, assign missing labels EMPTY, change K12 or change the separate own-exposure objective. The measurement of pre-onset versus current target spread must finish first. If it finds no spread, stop this proposal before implementation and report that result.

Write \(N=\bigcap_s\{X_s\notin F_s\}\), where \(F_s\) contains only distinct canonical facts genuinely checked false for this source document. Use explicit checked-negative records and rated-false assertions with their exact source/predicate provenance. Never use output rejection's exhaustive, endpoint-boundary or `source_false_masks` rules to invent this inventory. Missing pairs, missing relations and unlabelled slots add nothing to \(F_s\). Positive NONE and incoherent positive endpoint assignments retain their existing clean support; EMPTY remains one canonical outcome. Close forbidden raw-boundary aliases before computing masses, and reject a genuine positive/negative contradiction rather than subtracting overlapping events twice.

For a detached all-hidden circuit with shared root \(z\), let \(b_s(z)=P(B_s\mid z,H)\). An unconstrained slot has \(b_s=1\); an exhaustive spare slot has the existing EMPTY event. Let \(f_s(z)=P(B_s\cap F_s\mid z,H)\), evaluating a disjoint canonical union. Then
\[
 Z_{BN}=\sum_z P(z\mid H)\prod_s[b_s(z)-f_s(z)],\qquad
 q_N(X)=\mathbf1_{B\cap N}(X)P(X\mid H)/Z_{BN}.
\]
Root/event ratios from the existing exact circuit queries supply these factors; stable log differences and compensated document sums are required. A nonpositive or nonfinite normalizer is an error, not a new negative label. Exact document rejection from \(P(X\mid H,B)\), accepting only \(N\), samples this law without inventing a fieldwise factorization. Expected proposals per accepted document are \(P(B\mid H)/Z_{BN}\). Report forbidden canonical facts/provenance, alias closure, \(P(B)\), \(Z_{BN}\), predicted acceptance \(Z_{BN}/P(B)\) and observed proposal/accept counts. This first implementation uses exact rejection, not a capped retry followed by a different law; poor acceptance is a cost defect, not a reason to change the law silently.

The direct surrogate is \(C_\theta(X)=\sum_{j=1}^{12}E_{q_j(\cdot\mid X)}[-\log P_\theta(X\mid S_j)]\). Its unrestricted optimum is
\[
 r^*(X)=\mathbf1_{B\cap N}(X)e^{-C_{\bar\theta}(X)}
 /\sum_{Y\in B\cap N}e^{-C_{\bar\theta}(Y)}.
\]
The proposed tractable approximation draws M=4 whole-document candidates independently from \(q_N\). Score every occurrence with one independently drawn uniform noise time and Gaussian state, \(\widehat C_i=12[-\log P_{\bar\theta}(X_i\mid S_{j_i})]\). Deduplicate canonical whole-document assignments into support S and retain all independently drawn occurrence scores in each candidate's mean:
\[
 \bar C_x=\frac{1}{n_x}\sum_{i:X_i=x}\widehat C_i,\qquad
 r_U(x)=\frac{e^{-\bar C_x}}{\sum_{y\in S}e^{-\bar C_y}},\qquad
 \log r_U(x)=-\bar C_x-\operatorname{LSE}_{y\in S}(-\bar C_y).
\]
This uniquely minimizes \(\sum_{x\in S}r(x)[\bar C_x+\log r(x)]\) over the realized distinct canonical support. Proposal probabilities and duplicate multiplicities do **not** enter this normalization. The proposal still needs exact normalization and log q_N for sampling/diagnostics, not an importance correction in r_U. The occurrence scores and their duplicate averages are unbiased for C conditional on candidate draws; nonlinear exponentiation/selection does not guarantee lower true C. This replaces the initial, unexecuted self-normalized importance proposal, which approximated the unrestricted Gibbs law rather than optimizing this small realized-support objective.

Sample one canonical completion from r_U with its exact canonical log probability. Freeze support, all score draws, weights, probabilities and the selected clean assignment during the attached update. Do not differentiate entropy or selection weights. The cheapest comparison uses independent fresh times/noise, never the selecting scores. Restricted Gibbs necessarily beats uniform distinct-support weights on its selecting objective; that algebra is not experimental evidence of fresh improvement.

For every realized U this is a normalized completion law supported inside \(B\cap N\subseteq B\subseteq A\). Applying §6.3 conditionally on U and averaging preserves the direct upper inequality with \(E_{r_U}[C_\theta(X)+\log r_U(X)]\). Draw the attached branch/time/corruption independently of U; retain the existing half-branch factor, K multiplier, full canonical complete event, every free-field CE and intrinsic flow coefficient. The own-prefix branch uses the selected clean completion as its seed but retains its separately defined observed-event loss. No monotonicity of the auxiliary or own-exposure objectives follows.

The random support has a real cost: with \(\bar r=E_Ur_U\), averaging conditional-pool expressions gives \(E_UF(r_U)=F(\bar r)+I(X;U)\). A failure of M4 therefore rejects this finite-pool implementation, not surrogate-directed completion in general. No global optimum or adapted extraction benefit follows from pool selection.

The pool entropy is at most log4; therefore a smaller reported \(-\log r_U\) alone is **not evidence of reduced latent spread**. Measure selected completions' unknown-slot surprisal under the same original frozen \(q=P(X\mid H,B)\) in both arms, conditional on sampled canonical gold values, plus unknown positive-slot frequency. These are diagnostics, not mandatory directional signatures: a better surrogate can prefer an outcome unlikely under q. Across independent pools retain canonical duplicate counts, effective sample size, diversity and selecting-versus-fresh loss differences. Report directed versus uniform duplicate-merged weights on the same pool using the same fresh scores, without extra GPU calls. Average pool/fresh replicates within each canonical document before the existing paired document bootstrap; separately show checkpoint/batch variability. Require a lower fresh direct expression at the current checkpoint and no clear adverse gold-union CE; the pre-onset checkpoint tests non-regression only. The zero effect/tolerance values are paired with the existing measured95% interval, not a zero-point-delta gate or a self-chosen minimum effect. Freeze actual cohort cardinality and fixed gold-event/matching identities before execution, and reject missing/nonfinite signed measurements. Reports retain actual RNG index tuples for independent selecting/evaluating streams, immutable model/evaluator/cohort hashes and unchanged settings except the declared completion law.

Cost arithmetic, not a timing forecast: source encoding and matching are reused; four sequential detached head/circuit scoring passes are added per physical training microbatch, with M4 accepted conditional draws replacing the previous single draw and with no extra backward pass or encoder forward. Independent attached corruption replaces the score state, which is discarded immediately. Store only M canonical assignment/event tables and scalar weights, not M dense Gaussian states or M circuit graphs. Assignment storage is O(MQ) and alias-event storage is O(MA); root complement tables are O(QZ+FZ), where F counts checked-negative canonical events and Z=16 in production. At the configured padded-slot cap8192, M4 integer assignments with one relation and eight token/byte integers take at most2,359,296 bytes at64 bits per integer, excluding Vec/event metadata and aliases. One additional state-sized f32 scratch array costs the §10 formula: at the deliberately hypothetical Q2048,R638,n16000 it is529,514,496 bytes, not a measured production batch. Peak device memory should remain one sequential detached score pass plus the retained source caches, but exact live/backing peaks and wall time require Spark measurement. Rejection cost depends on genuine negative mass; the cheap tier must report it before accepting this design.

Operational order: the initial GPU window is read-only diagnostic only and must restore the unchanged production binary/configuration. H041 deploys first. Only a surviving, independently reviewed H042 may then be implemented on that actual deployed source and deployed once, resuming the latest checkpoint with unchanged data/cursor/cadence. Observe a finite update and durable save; the next validations must still show first-step and last-step F1 together.


## 7. Exact training algorithm, one attached pass

**PROVEN — objective definition:** Each optimizer update averages documents, not target-count-weighted events. The required direct term is \(F_{\bar\theta}(\theta)=\mathbb E_{r_{\bar\theta},j,q_j}[K(-\log P_\theta(X\mid S_j))+\log r_{\bar\theta}(X)]\). It upper-bounds observed-data negative log likelihood in expectation as above. The gradient treats r and the sampled state as fixed. The optional-in-mathematics but required-by-D4 own-exposure term is separately identified and does not replace or halve F.

**GUESS — selected exposure weights:** Use a Bernoulli branch with probability one-half each and coefficient one for own exposure. Direct attached loss is \(2[K(-\log P_\theta(X\mid S_j))+\log r(X)]\); own attached loss is \(2[-\log P_\theta(B\mid S_j^{own})]\). Their expectation is F plus own exposure; the branch weighting is essential. The entropy contributes to reported bound values but has no θ gradient. Coefficient one, half branching, seed law below and time-network width64 are engineering guesses, not proved optimal. Cheapest measurements: per-time gradient variance and effective direct-example counts; confident-error coverage/recovery; isolated prefix/head wall time; held-out conditional likelihood after the adaptation window. Never describe this total objective as the exact ELBO.

1. **READ FROM A SOURCE / definition:** Encode the immutable source once; build its existing document slot plan, legal aliases, supplied constraints C and relation domains. Retain all-to-all within-document slot reads and shared document root (D1,D7).
2. **PROVEN — definition:** Run one detached all-hidden circuit for matching/inventory, retaining40 matching proposals independent of extraction's draw allocation. Assign gold once; construct the exact per-slot union event B. Known exhaustive spare slots are EMPTY; partial-source unknown slots are not. Reject contradictory supplied conditions and impossible observed events explicitly.
3. **PROVEN — definition:** Form and sample frozen canonical completion r as §6.3; compute log r. For complete singleton targets r is a point mass and log r=0. Keep one document clean sample, not one independent clean value per field.
4. **PROVEN — definition:** Draw attached noise index j uniformly1…K, the branch Bernoulli and all RNG streams using document-occurrence, logical slot, semantic field, noise index and purpose identities, separate from packing/padding.
5. **PROVEN — direct branch:** Corrupt every free field of sampled X directly at its support-specific qj. Supplied fields stay exact. At j=K all free fields are H. Run one attached denoiser/circuit; compute complete canonical document NLL and the direct loss above. All free fields, including softened correct ones and sampled unknown completions, participate in this variational expectation; unknown completions are latent integration samples, never gold assertions.
6. **GUESS — own branch seed law:** If j<K, choose seed index s uniformly from j+1…K, draw q_s using the same completion X, and run detached actual reverse calls s→s−1→…→j. If j=K use H directly. Freeze completed documents' state without removing their graph inputs. At the destination run one attached denoiser and the observed-event exposure NLL above; no gradient through categorical draws or prefixes. This includes H-origin prefixes and corrupted-origin one-step prefixes. It is not qj and is not an unbiased ELBO sample.
7. **READ FROM A SOURCE / definition:** Keep independently valid checked-negative, coverage, evidence-span, alias/same-entity and duplicate objectives with their own masks and explicit coefficients. Log them separately; they are outside F and the diffusion variational derivation. Do not blanket-mask them because a field was softly shown.
8. **PROVEN — definition:** Average the selected branch loss and separate auxiliary terms across logical documents, then backpropagate once. Log direct versus own counts, j and actual five-field (a,σ) inputs, requested/executed prefix lengths, completion entropy, positive/EMPTY/unknown contributions, complete CE, observed event CE, visibility, nonfinite failures and confident-error recovery. Preserve document, completion, trajectory and RNG identities.

**GUESS — denoiser time input:** Each slot receives the ordered15 finite values (j_f/K,a_f,σ_f) for its five semantic fields. Supplied fields use (0,1,0) with their exact-constraint mask; singleton fields use their singleton marker through the legal-domain metadata. A shared SiLU MLP15→64→2H adds H features before the first source read and H after graph mixing before the second source read. Thus relation/endpoint/byte heads, transitions, local/root gates and document summaries receive actual noise information. Keep a single constant query bias; delete the four EMPTY-depth unaries. Width64 and insertion points are guesses to measure, not requirements derived from a paper.

**PROVEN — D3 input definition:** Retain exactly \((1-\rho_f)E_{MASK,f}+\rho_f\sum_v Z_f(v)E_f(v)\). Endpoint embeddings use each joint raw-boundary value's existing token/offset embedding plus separate NONE and inactive embeddings; no token/byte marginal product replaces Z. Add finite soft evidence once to the fresh encoder-conditioned circuit: relation log factor κρ(Z_R(v)−1), endpoint positive factor κρ(Z_f(v)−Z_f(⊥)), with inactive reference factored out of the complete measure; κ=softplus(raw)>0, initial3. Apply each raw-boundary factor identically to every alias and integrate it in conditional-byte messages before normalization. This is a learned task-specific circuit tilt, not the analytic Gaussian likelihood or multiplication of past posteriors. **GUESS:** these retained evidence strengths/centering improve learning; the exact normalized model is defined even if their empirical usefulness is poor.

## 8. Extraction, candidate pool, scores and reports

1. **PROVEN — definition:** Encode source once, build supports/constraints, initialize every free field H with uniform legal distribution and visibility0. Supplied fields remain exact. Run the single K-loop with call c=1…K corresponding to noise j=K+1−c.
2. **PROVEN — definition:** At each call build its time-conditioned query/evidence and normalize one fresh joint circuit. Record this actual call's fixed-target probabilities and output readout. Do not average its clean marginals into the next state.
3. **PROVEN — definition:** If j>1, draw one unrestricted clean whole-document joint assignment and bridge every free field to j−1. At j=1 the reverse reconstruction kernel is the final circuit's clean joint law; its clean sample completes the generative process without another denoiser call. No continuous Y0 buffer is needed. Every free finite observation before that reconstruction has full support and remains revisable.
4. **GUESS — output coverage policy:** Keep160 positive output proposal draws per slot in total, separate from unrestricted reverse/completion draws. Let b=floor(160/K), r=160−Kb; use b draws on the first K−r calls and b+1 on the last r calls. K12 gives13 on calls1–8 and14 on9–12; K10 gives16 each. Keep EMPTY and the final legal marginal-modal tuple, capacity162; skip the modal tuple only when it fails the existing emitted-span validity rule. Output proposal rejection is allowed only here and never changes the normalized reverse law.
5. **READ FROM A SOURCE / definition:** Deduplicate raw tuple proposals per slot; evaluate every candidate's exact canonical event probability and each slot's EMPTY probability under the final call K circuit. A fact's ranking score is the maximum over slots of log P(event)−log P(EMPTY), not a probability and not a slot-probability sum. Apply the existing ontology/document constraints and duplicate rule; retain an exactly named winning-slot event probability. Repeated proposals do not increase probability. No separate learned scorer, no earlier-circuit score and no averaged-trajectory probability decides output (D8).
6. **PROVEN — reporting distinction:** This deterministic ranked/filtered extractor is a decision procedure using the final diffusion circuit. Its chosen fact set is not asserted to be an ancestral sample from pgen. The perfect-posterior distribution theorem is about the complete ancestral kernel including final reconstruction, not about F1-optimal proposal selection.

**READ FROM A SOURCE / definition — D9:** Every validation retains paired first/last F1 and fixed-target gold logP at calls1/K on identical documents; all calls1…K retain actual selected rows, raw bytes, native predicate, winning slot, event/EMPTY probabilities, judged right/wrong/unjudged status, source/language and canonical document hash. Targets are assigned at the first call and remain fixed, never reselected best slots or shrinking events. Preserve per-call per-source curves, positive/EMPTY/endpoint chain-rule contributions, owner movement separately, fixed-hidden-target reveal checks, synthetic same-marginal/opposite-correlation tests, wrong-state recovery and another-slot perturbation. Report harmful or absent refinement with uncertainty and cost, not as a hidden exception. Conditional gold logP can fall along an exact self-generated stochastic path; that is not a reason to hide D9 or a proof of usefulness.

## 9. Implementation change list and clean cutover

**READ FROM A SOURCE — implementation record:** Locations in this table refer to the pinned source and describe the implemented H033 replacement, not a second future code path. H034/H035 retain actual runtime evidence for that source. The later H036 intrinsic-optimizer change below supersedes only circuit AdamW and its checkpoint semantics; it requires its own affected-path verification before deployment.

| Evidence | Files | Change and deletion |
|---|---|---|
| READ FROM A SOURCE / proposed design | `crates/dre-relations/src/field_state.rs:51–85,163–238,278–315,368–397` | Replace token/byte-marginal persistence with canonical boundary maps, centered master Y, full log Z, five field times, supplied constraints and shared direct/bridge routines. Delete `advance`, `advance_hidden`, shown/sharpness constructors, η averaging, absent/depth recurrence and separate byte visibility families. Reuse sequential buffers, never retain all K states. |
| READ FROM A SOURCE / proposed design | `crates/dre-relations/src/triplet_head.rs:26–56,361–503,802–850` | K12, actual time MLP/query injection, raw-boundary expectation/evidence, unrestricted full-document clean draw and per-call output counts. Delete `empty_depth_bias[4]`, marginal-as-state APIs and fixed40-per-extraction-call assumption. Keep constant query bias, evidence-span features, graph and circuit. |
| READ FROM A SOURCE / proposed design | `joint_circuit.rs:1760–1874,2384–2463`; `circuit_sample.rs`, `circuit_byte_aliases.rs`, `circuit_byte_condition.rs`, `gpu_byte_evidence.rs`, `gpu_sampling.rs` | Add normalized per-boundary pair evidence in every byte/token contraction; exact canonical whole-document complete event, observed union event and conditional completion sampling. Draw one conditioned shared root across slots; sample all outcomes without emitted-span rejection. Canonical EMPTY absorbs endpoint aliases by integration, not duplicate labels. Existing output-positive proposal sampler remains only an output proposal API, never a reverse API. |
| READ FROM A SOURCE / proposed design | `gpu_pool.rs:217–245`; proposal tests | Allocate capacity162 from total160 plus EMPTY/modal. Derive counts by K formula; delete `2+K*uniform_draws` and uniform40 trajectory assumptions. Preserve per-slot raw deduplication/final scoring. |
| READ FROM A SOURCE / proposed design | `src/train/production_triplet.rs:233–309,414–505,1029–1168` | Replace corruption, depth/prefix sampler and separate positive/conditional-EMPTY count-normalized main objective with §7. Add exact frozen completion and entropy reporting. Delete15% hidden atom, U(0,1] time, shown/sharpness/top-wrong rates, hidden-only updates and old depth exposure weights. Keep independent valid auxiliaries and40-draw matching inventory. |
| READ FROM A SOURCE / proposed design | `src/train/production_query.rs:11–53`; metric writers/readers | Replace literal metric slices41…49 and target-start54 with one schema for actual noise times, branch/prefix/completion identity and bound components. Delete old four-column origin/depth labels, not pad them with zeros. |
| READ FROM A SOURCE / proposed design | `src/extract.rs:313–425`; `src/eval/{modes,production_validation,diffusion,loss_stages}.rs`; `src/train/production_gold_likelihood.rs`; `src/bin/triplet_influence.rs` | Use only the shared K-loop in all supplied/proposed/custom-ontology paths; retain first/last1/K and all actual-call rows, fixed target events, paired source diagnostics and RNG identity. Delete every four-step/η caller and hidden-only shortcut. |
| READ FROM A SOURCE / proposed design | `src/config.rs`; `src/train/checkpoint_bundle.rs:119–142,278–313,382–407`; `production_loop.rs` | New current-only model/state/forward/reverse/time/objective/RNG/output/report identities, exact grid solver/hash and K. No flags, shims, silent metadata relabel or native old-head loading. Distinguish optimizer update from reverse call. |
| READ FROM A SOURCE / proposed design | `src/train/checkpoint_conversion.rs`; `src/bin/migrate_soft_diffusion.rs`; `production_checkpoint.rs:30–80` | Explicit immutable source→new destination conversion described below. Remove old shape/depth assumptions, never reinterpret four moments as a time network. |
| READ FROM A SOURCE / proposed design | Scheduled evaluator source/config, `README.md`, `docs/SPEC.md`, `docs/triplet_diffusion_design.md`, `docs/references/soft_diffusion.md`, `experiments/README.md`, `PLAN.md` | Replace current labels/policies/summary[1,4] with dynamic[1,K], update binary/policy/schema hashes together. Preserve cohorts, historical results and cadence. Move old mechanisms to dated history; never delete sources/pins/must. Do not invoke scheduling during this task. |

### Saved-state migration

1. **READ FROM A SOURCE / definition:** Pin a complete frozen source bundle, source commit, all member hashes, parameter/optimizer inventories, full-width loader/RNG cursor and resume progress. Write a different destination; never mutate `latest` or the source.
2. **READ FROM A SOURCE — current H036 migration definition:** Preserve unchanged neural encoder/source/graph/pointer/auxiliary/circuit-generator payloads, IDs, dtypes, moments and tensor-local clocks exactly. Intrinsic initial/transition logits are intentionally transformed to normalized log weights with retained IDs; their obsolete Adam state is deleted, not preserved. Preserve neural optimizer hyperparameters, consumed tokens, full-width data/packing/recovery cursor, elapsed time and learning-rate schedule. This is a warm start under a new objective/optimizer, not bitwise old-objective continuation. The original all-circuit-payload/Adam-preservation statement is historical and superseded for these two intrinsic tensors only.
3. **PROVEN — definition:** Remove the EMPTY-depth vector and all optimizer entries for its ID. Slice relation/token/byte visibility/evidence family tensors and their first/second/optional maximum moments to relation/endpoint coordinates, retaining meaningful relation/token-family coordinates and their clocks; delete obsolete byte-family coordinates. New time MLP and genuinely new input/embedding parameters receive new IDs, stated initialization, zero moments and clock0. The per-example latent is not a checkpoint parameter.
4. **GUESS — initialization:** Retain constant query bias and unchanged learned graph interaction, use ordinary existing linear/embedding initializers for new parameters, and retain the gate/evidence effective initial values stated above where new coordinates are needed. Warm-start usefulness is unmeasured; there is no first-call parity promise.
5. **PROVEN — definition:** Write a retained/removed/initialized coordinate manifest and full new mechanism identity; reject missing or partial optimizer state. Reset only old best/latest selection values under a new selection identity, keep old values in provenance, and begin a new best directory. Preserve data progress and indefinite-run setting. Old bundles fail native load; migration is explicit and current-only.

### Tests required before a model run

**READ FROM A SOURCE / proposed tests:** Implement CPU/device parity of direct/bridge moments and composition; joint root/slot/byte sampling with identical marginals/opposite correlations; exact canonical alias normalization and completion entropy; whole-document conditional event probability/sampling; positive NONE versus inactive/EMPTY; supplied contradictions and inventory semantics; n1 and heterogeneous support times; stable log-state mapping and no support deletion; finite log evidence and fresh normalizer; one-attached-pass branch/time scaling; unknown integration and exhaustive EMPTY eligibility; graph response/padding/document isolation; all K report rows/fixed targets; pool total160/capacity162 and final-circuit scores; conversion exact retained tensors/moments/cursors, removed IDs, new clocks, strict old rejection, source immutability and next Adam update. These future model/device tests were not run here.

## 10. Costs, guesses and next steps

**MEASURED — existing recorded references:** The completed investigation `.agents/true-diffusion-design.md` §9 cites the production run's updates6001–6480,480 updates/1664 physical microbatches: outer update61.160s mean; detached matching .433s/update; corrupted prediction .844s/update; later prefixes3.221s/update; later prefix scope .499950s/call; checkpoint I/O8.282s/update outside update. These are asynchronous host scopes, not isolated GPU kernel times. Recorded extraction sums give about1.54s/native document and3.696s/scheduled document; regular54-document validation mean117.125s. Allocator backing peak79,705,700,864 bytes is not live memory; RSS peak1,690,574,848 bytes. The same investigation records an owner-supplied slow-core release build about2.8 hours. No Rust build or GPU measurement was run here.

**GUESS — cost formula:** Let E be source encoding, H one recurrent head/circuit, S one output proposal, J one unrestricted document clean draw, G one Gaussian update, and O output work. Current extraction is roughly E+4H+160S+O; proposed extraction is E+12H+160S+11(J+G)+O, plus the final clean reconstruction draw if materialized. Eight extra heads are real; multiplying entire end-to-end latency by three is not a measured forecast. Added pair evidence/time input and alias contractions also cost work. Training now adds conditioned completion/event computation and long detached own prefixes, while retaining one attached pass and reusing source encoding. No defensible total update-time forecast exists without those isolated measurements; the previous investigation's roughly70s legacy-prefix illustration excludes this repaired partial-data objective and is not adopted as a forecast.

**PROVEN — memory arithmetic:** A single f32 state-sized array costs \(4\sum_d Q_d[R_d+\sum_{f=1}^4n_{d,f}]\) bytes. With hypothetical Q2048,R638,n16000 this is529,514,496 bytes per array; centered Y/log Z, noise and temporary work must be counted separately. This is shape arithmetic, not a measured batch. Sequential buffers avoid a K-fold state history but cannot make new pair coordinates free.

| Evidence | Remaining guess | Cheapest settling measurement |
|---|---|---|
| GUESS | K12 repays two extra calls versus K10 | Matched retrained K10/K12 adaptation windows and D9/D10 quality/cost, not truncating one model's grid. |
| GUESS | Half direct/own branch, own coefficient1 and uniform seed law | Per-time direct counts/gradient variance, confident-error coverage/recovery, detached-prefix seconds before a long run. |
| GUESS | Time MLP width64 and two insertion points | Actual parameter/latency cost and time-sensitivity gradients; held-out CE after the adaptation window. |
| GUESS | Confidence gate and finite learned evidence tilt | Reveal/revision diagnostics and held-out calibration by support/time, preserving D3 and normalized probabilities. |
| GUESS | Current circuit capacity64 local/16 document is sufficient | Tiny dependency fit first, then held-out full-joint CE and missingness diagnostics; no unmeasured capacity increase. |
| GUESS | Existing warm-start and auxiliary coefficients are useful | Registered matched adaptation versus appropriate initialization, separate CE/auxiliary/EMPTY accounting. |
| GUESS | How many updates adaptation needs | Determine from existing checkpoint swing and new loss/time-input settling in a prospective probe; never invent an F1 forecast or fixed cheap success window. |

### D1–D10 impact

| Property | Evidence and effect |
|---|---|
| D1 | PROVEN — defined noise acts only on annotation coordinates; emitted boundaries remain source addresses. |
| D2 | PROVEN — log-simplex full support at finite times; no absorbing predicted value; supplied constraints exact; numerical limits explicit. |
| D3 | PROVEN — required mask/value mixture and fresh normalized soft evidence retained; time features do not replace the state. |
| D4 | PROVEN — direct corrupted complete-completion objective has the derived weighting; detached own states receive separate attached likelihood; unknowns integrated, never EMPTY by default. |
| D5 | PROVEN — explicit Markov q, exact clean-conditioned reverse mixture, H start and K reverse transitions. GUESS — K12's quality/cost utility remains unmeasured. |
| D6 | PROVEN — same support, map, actual field times and bridge routines; own trajectories included. GUESS — sufficient confident-error exposure remains to measure. |
| D7 | READ FROM A SOURCE / definition — retain all-to-all document graph and shared root every call. |
| D8 | PROVEN — final call K circuit supplies event/EMPTY probabilities and probability-derived scores; no separate learned scorer. |
| D9 | READ FROM A SOURCE / definition — paired1/K, all rows, fixed targets, reveal/dependency/perturbation/recovery checks retained; harmful refinement reported. |
| D10 | READ FROM A SOURCE / definition — record complete time/memory/quality for each tested K; no utility or runtime improvement asserted. |

**PROVEN — approval question:** No D-property is removed by this design; no owner deviation question is required. Numerical exactness claims are explicitly limited to the mathematical process and reference tolerances, not a nonexistent f32 theorem over every Gaussian value.

### Steps from proof to trained model

1. **READ FROM A SOURCE / current task:** H033 commits theory registration before any check, receives independent technical review, then runs the local CPU reference once and preserves every result. Stop if a required identity is false; repair the mathematics prospectively, never retune exposed seeds or thresholds.
2. **READ FROM A SOURCE — historical implementation estimate, now source implemented:** The coordinated files in §9 include pair-coordinate state/evidence, unrestricted conditional document sampling, completion entropy and checkpoint conversion; this was materially more work than raising K. Owner subsequently approved implementation and the source is implemented; real CPU/device/native/CLI evidence is recorded separately under H034/H035. The original unmeasured engineer-time estimate is historical. Stop deployment on any required normalization, alias, supplied-field, gradient or migration failure; the H033 reference alone prepaid no Rust/runtime proof.
3. **READ FROM A SOURCE / future protocol:** Register a cheap CPU/device parity and synthetic dependency tier before GPU work; use the runner's existing operational procedure only when separately authorized. The recorded release-build planning cost is about2.8h on the stated slow cores; exact future build/device-test time and GPU minutes are GUESS until measured. Stop before long training if arithmetic/sampler/graph/time checks fail.
4. **GUESS — future training probe:** Register frozen initialization, complete objective/RNG identities, real per-time exposure, memory/live-allocation and isolated completion/prefix/head timings. Start from explicit converted immutable weights; stop on nonfinite state, unknown-label fabrication, missing direct bound mass, excessive cost or unusable gradient/exposure. No quality verdict from one checkpoint.
5. **READ FROM A SOURCE / future adaptation comparison:** Follow `experiments/README.md` matched arms, checkpoint/seed window and document bootstrap; measure proper held-out likelihood first, then D9 F1/refinement, cost and K10/K12. Adaptation duration must be registered from observed swing, not guessed here. No GPU, production pause, service action, merge, push or deployment follows from a mathematical PASS.

## 11. CPU evidence and independent review

**READ FROM A SOURCE:** H033 is the next free ledger id by owner instruction; H023–H030/H032 are on `self-evidence-test` in `-loop-switch`, H031 on `three-steps` in `-three-steps`. `experiments/ledger/H033-true-soft-diffusion.json` was committed before checking. `experiments/tools/validate-entry.mjs` supports dedicated registrations; `runner.mjs` has no dedicated command dispatch and `decide.mjs` expects paired extraction-document reports, so fabricating such reports would be wrong. This proof tier records each required check as PASS/FAIL directly, never a SURVIVES/KILLED extraction verdict.

**READ FROM A SOURCE:** `experiments/results/H033-critic-review.md` retains the independent review's technical objections and responses. The decisive repair was rejecting U as the training score despite its tighter upper bound; the final objective uses proper clean NLL. Other repairs fix canonical completion entropy, exact supplied-event semantics, explicit fixture/seed/sample counts, finite numerical scope and deterministic reverse-law checks separate from sampling diagnostics.

**MEASURED — single registered run:** `H033_ACTUAL_MAX_SUPPORT=638 bun test experiments/tools/true-soft-diffusion-reference.test.mjs` passed **1 test,0 failures**, in3.10s wall (reference computation3.075s). The approved committed registration was `4ab81afad675fde085b9151a3e9a6461a8aab6b9`; dedicated registration validation succeeded before the run. `experiments/results/H033-reference-checks.json`, SHA256 `8cfdc663184288c5827a7184ad4a4604e75a5fcbbbf0e372285c91b56a20e712`, records all14 required sections PASS,14 schedules/168 rows,78 moment cases,796 deterministic Bayes identities,280 soft-state cases and560 scalar statistical comparisons. No Rust build, GPU or model inference was run.

**MEASURED — numerical detail:** Maximum pointwise reverse log-density error was1.63425e−13; maximum f64/f32 scaled roundtrip errors were3.61888e−13/4.17881e−7 and f32 normalization error3.16983e−7. The stress fixtures produced386800 temporary f32 exponent underflows while every stored legal log probability remained finite: this is why exponentiated probabilities cannot be the master state. Maximum mean/covariance deviations were2.4362/2.4772 standard errors. The reported six-SE simultaneous normal-approximation estimate is1.10498e−6, not an exact finite-sample guarantee.

**MEASURED — nontrivial objective gaps:** On the constant two-field predictor, K12 has negative ELBO3.331369, diagnostic U sum5.089712 and training CE sum12.597865 (CE−ELBO gap9.266496); K10 has3.084119,4.635659 and10.498221 (gap7.414102). Summed quadrature order differences were2.37e−14/1.96e−14, not certified integration enclosures. Partial observed event NLL was.0010005, while completion-ELBO values were4.387518/4.112375 and complete-CE-plus-entropy bounds27.004240/22.388008. Naive event CE.0010005 fails to upper-bound the example bridge KL1.887146/1.854470. These large gaps are reported rather than presenting CE as the exact ELBO.

**MEASURED — joint distinction and objective repair:** For K12, same-value frequencies were27032/30000 for the positive-correlation joint and3082/30000 for the negative one; K10 gave27065/30000 and3004/30000. Independent clean-field projection instead has four probabilities.25 and total variation.4 from either target. The improper-U fixture has true binary posterior.6 but U-optimal prediction.716395; this supports using proper CE for the selected objective. `experiments/results/H033-reference-outcome.md` records each registered requirement's PASS and the retained numerical limitations.

## 12. Conditional deployment and commit-only rollback

**READ FROM A SOURCE — assistant verification procedure and H035 history:** Source inspection, H033 and ordinary Bun scheduler/guard checks are not model execution. CPU diagnostic caps, earlier local-Vulkan admission and numerical criteria were assistant verification instructions, not literal owner decisions. Their negative attempts and prospective reviews remain recorded. The owner identified the production target as the remote Spark GPU; actual CUDA evidence supersedes local-Vulkan admission. H034's completed CUDA/native/public evidence applies only to unchanged relevant paths. The owner subsequently approved the H036 circuit-optimizer revision below, so the intermediate circuit-AdamW candidate must not deploy.

**READ FROM A SOURCE — operational identities:** The existing trainer is `dre-shared-scorer-20261101.service`. Its original root is `/home/christos/dre-scratch/triplet-runs/soft-diffusion-20261114-defect-fixes-e5afc725`; its original `run/latest` is never modified by migration or the new trainer. The matching timers are `dre-soft-diffusion-scheduled40-20261112.timer` and `dre-soft-diffusion-heartbeat-20261112.timer`; similarly named unrelated services/timers remain untouched. Read current unit contents before any action rather than treating these observations as a timeless host configuration.

**READ FROM A SOURCE — forward bindings, selected after admission:** Let S be the exact committed source tip recorded in H035 results, and N be the new forward run root `/home/christos/dre-scratch/triplet-runs/gaussian-soft-diffusion-20261116-` followed by S's first eight hex digits. Import a verified Git bundle containing S and its rollback base into N/source. Build with `cargo build --locked --release --features cuda --bin prod_train --bin migrate_soft_diffusion --bin eval_modes` in an isolated target, recording source/tree, command, elapsed seconds and executable hashes. No `reset --hard`, `rsync --delete`, active-binary replacement or source/latest write occurs during preparation.

**READ FROM A SOURCE — current service bindings:** The one existing unit receives N/source as working directory, the admitted new `prod_train`, N/options.json and the current `experiments/tools/diffusion-production-guard.mjs` as its provenance check. Its pinned receipt identifies full committed source members, actual CUDA build/binary hashes, options, untouched original checkpoint and exact rollback range. `--verify-only` checks file provenance without GPU/service actions; the real pre-start check additionally requires idle GPU and absence of prior trainer executables. The guard is not a substitute for native model loading. N/options.json retains original data, batching, loader/RNG progress, validation24 and checkpoint1 cadence, changing output to N/run. The converted checkpoint and the one admitted actual production-batch update both write only N/run/latest; the indefinite service resumes that already-updated run.

**READ FROM A SOURCE — exact clean-boundary order:** Stop only the matching scheduled40 timer, drain its current execution and ExecStopPost finalizer, and resolve its pause marker while the original trainer is still available for any required restoration. Then acquire the exclusive runner lock, gracefully stop/save the current trainer, verify finish/no worker and a complete stable manifest/resume, and acquire `/tmp/dre-gpu.lock`. Only then convert to the new destination and run the one CUDA update. Release that GPU lock before starting the one indefinite service. Failure before admission means no switch, not a relaxed check.

**READ FROM A SOURCE — reports and heartbeat:** Rebind the existing scheduled40 service to committed `experiments/tools/scheduled-diffusion.mjs`, the new evaluator/bundle and its explicit current config. Retain the existing240-step state/model history and15-minute cadence; the SHA-pinned existing diagnostic helper still owns runner lock, clean pause, GPU lock and verified restart. The summary validates actual calls1..12, current mechanism/model/evaluator/cohort identities, serialized canonical observed events and every per-call event digest, fixed triple membership/training slots, unavailable likelihoods and emitted/unscored outputs, then compares1/12 without a quality threshold. Rebind only the matching heartbeat to current metrics/latest and preserve its cadence. Observe the first service checkpoint, native54 first/last side by side, scheduled40 identities, finite losses, current heartbeat and no new restarts. Report warmup separately from later update wall time/memory; short runs do not establish extraction quality.

**READ FROM A SOURCE — reverse operational mapping:** Record the exact `e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d..S` range before host import. If rollback is required, revert that range, rebuild and regenerate consistent current service/guard/options/evaluator/heartbeat bindings for the reverted commit and the unchanged original run/latest. Do not assume rebuilt bytes equal a historical binary hash. No additional old bundle, unit/config/source directory copy, feature flag, compatibility shim or dormant recurrence is created; existing checkpoints and the ignored frozen verification copy remain. The exact deployed S, actual commands, paths and hashes belong in the deployment receipt, not an invented pre-execution success statement.

**READ FROM A SOURCE — canonical conditional correctness:** Canonical EMPTY semantics remain active even when endpoint weights are absent and storage is shared. Both circuit preparation paths select the EMPTY/positive relation branches from the semantic `no_relation` field, never from the optional separate `empty_call` buffer. Otherwise an observed active endpoint could condition on raw EMPTY encodings, a different event than the canonical annotation B, corrupting the completion entropy denominator. The independent136-outcome CPU oracle and all its assertions remain unchanged; `experiments/results/H034-canonical-entropy-repair.json` gives the derivation and verification status. This is a production correctness repair, not a D-property deviation or capacity change.

**MEASURED — completed canonical conditional evidence:** The standalone136-case CPU law/entropy test passed1/0/0 in657.20seconds, with total0.999999745282 and expected log r−3.971016814630 versus independentFP64−3.971017581260; rootresponse0.229962598914. The owner/critic-approved single actualVulkan2048-draw phase passed1/0/0 in67.02seconds: jointTV0.084690882693, unknownTV0.035574885708 and empiricalElogr−3.958454536740 againstFP64−3.971017581260, with all original per-draw/aggregate criteria unchanged. Earlier wholeCPU timeouts remain FAIL. The50-test admission still requires Gaussian/device/native/public/authentic/host results; these circuit results do not prove a model update or deployment.

## 13. Finite Gaussian arithmetic and prospective admission

**MEASURED — original failed criterion:** The actual Vulkan state test returned endpointY0.03435036 versus CPU0.034343302, exceeding its registered2e−6 relative criterion. Identical host-noise affine arithmetic differed by at most1.1921e−7 directly and2.3842e−7 through a bridge. A1,141,195-coordinate probe across support sizes1,2,3,4,5,638,4096,16000 and finite times1…11 found raw GPU/f64 error1.19376e−4, versus CPU-f32/f64 error1.68437e−6. At all88 per-support/time error maximizers, replayed uniforms and raw outputs were identical; cosine error reached3.40683e−5, logarithm4.46154e−7 and radius2.19280e−7. Thus the registered device-transcendental criterion was too tight, not evidence of a wrong affine field or stream. Results remain in `H034-device-checks.json`, `H034-gaussian-parity-diagnostic.json` and `H034-gaussian-component-diagnostic.json`; diagnostics do not become admission.

**READ FROM A SOURCE — numerical API, not a new diffusion paper:** [Vulkan1.4.368 Tables115/116](https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#spirvenv-precision-operation), source commit `fa30d4e312e843193601be7cb926c7e25d9ec885`, specify native cosine absolute error≤2−11 only inside[−π,π], and logarithm absolute error<2−21 near one. Normal f32 rounding need not be nearest; the GPU proof uses a full-ULP relative unit2−23, not the CPU nearest-rounding unit2−24. Existing `vendor/cubecl-wgpu/src/backend/vulkan.rs:49–90` adds NoContraction to addition/subtraction/multiplication; this implementation does not change that backend.

**PROVEN — finite transform repair and CPU domain check:** Midpoints are formed by exact multiplication by2−23, not a division with a2.5-ULP allowance. Foru≥1/2, let z=(u−1)/(u+1) and approximate ln(u) by eight positive Horner terms2z(1+z²/3+…+z14/15). Its omitted relative tail is at most3−16/[17(1−1/9)]=1.53732e−9. The computed sign stays negative; native log is used only below1/2, away from the near-one sign problem. Use angleτf32(v−1/2) and output−√(−2ln(u))cos(angle); the untruncated identities are exact, while the truncated logarithm is explicitly an approximation, not an exactly Gaussian polynomial law. Exhaustive host-f32 checking of all8,388,608 midpoints found finite negative logarithms, maximum relative log error2.11244e−7 and maximum signed angle3.1415922642<π. The full-ULP analytic enclosure also covers other allowed f32 rounding modes. `H034-gaussian-budget-derivation.json` records this CPU evidence; it is not a GPU execution.

**PROVEN — derived allowance, not observed-max fitting:** Write u_round=2−23 and γm=m·u_round/(1−m·u_round). Stable-log error fitsγ128; the inherited inverse-square-root/division radius enclosure is8.16598e−6 relative, belowγ74=8.82157e−6. Angle rounding and the cosine1-Lipschitz property, final multiplication and cross terms fitγ256=3.05185e−5 beyond native cosine's2−11 error. Hence a raw draw of ideal radius r has error at most r(2−11+γ256), under the stated ordinary-FP32 instruction requirements. The ordered legal-coordinate mean, division and subtraction errors propagate this allowance into centered noise; a bridge adds |A| times the prior allowance plus its noise scale times the new allowance. Log-softmax is2-Lipschitz in infinity norm, giving2(a/σ²) times the largest field-coordinate allowance. The analytic constants/series/domain are numerically checked in the cited CPU receipt; actual compiled-device conformity remains a required test, not a universal compiler assertion.

**READ FROM A SOURCE — one current policy and unchanged contract:** `NOISE_ID` is `indexed-mix32-open23-f32-box-muller-atanh8-signed-angle-ordered-center-v2`. CPU state residual criteria2e−6/4e−6/8e−6, sample counts, seeds, moment/covariance thresholds and exact padding checks are retained. The GPU test first executes the actual shared production affine helper with identical host inputs/noise against independent f64 arithmetic without Gaussian allowance, then adds only the derived noise propagation to its original residual criteria. Empty padded reductions return zero rather than form0/0. No D-property, model capacity or checkpoint progress is changed; the new identity is recorded on fresh conversion from nativev9. `H034-gaussian-numerics-amendment.json` requires independent prospective critic approval before the revised test runs. All50 tests and native/public/authentic/host gates still apply; no deployment or quality result is inferred.

### Historical finite-v1 sentence, superseded before deployment

**READ FROM A SOURCE — original numerical policy, historical:** Actual portable Cube kernels use two open23-bit midpoint uniforms and f32 Box–Muller, with the same CPU oracle operation order. This avoids requiring shader f64 on local Vulkan and runs the same implementation on CUDA. It differs from H033's finite32-bit/f64 numerical oracle, not from the declared real-arithmetic Gaussian process; it is explicitly a finite-machine approximation, with no endpoint clamp, probability floor or redraw.

### Current Spark CUDA evidence and canonical-query repair

**MEASURED — Spark CUDA first window, 2026-11-16:** Fourteen of nineteen device cases passed, including padding, both shared-root laws, canonical sampled entropy, state/noise, byte VJP and direct/own weighting. `gpu_sampled_pool_smoke` failed: the fully supplied canonical-event NLL was0.5106724 rather than0; four device cases and every native/public/authentic gate remained unexecuted. The unchanged original trainer and matching timers were restored at12:30:09CET, with zero service restarts. No migration or cutover occurred. See `experiments/results/H034-spark-cuda-first-window.json` and `H034-spark-cuda-query-repair.json`.

**READ FROM A SOURCE / symbolic derivation — canonical query repair:** Supplying boundary3 for subject-end and object-start conditions on four raw token/byte encodings because boundary3 has two aliases. The hard byte kernels already normalize over those four; `canonical_raw_events` incorrectly left a fully observed single encoding unchanged. Therefore its query measured one encoding's conditional mass instead of the canonical event's probability1. The repaired query closes observed boundary aliases and deduplicates overlapping/already-expanded unions, retaining correlated alternatives, unknown-field integration, singleton positive NONE, EMPTY endpoint integration and incoherent positive outcomes. The independent oracle and assertions remain unchanged; the source repair is not a runtime PASS. Exact-source Spark build and affected/remaining CUDA, native, CLI and authentic gates still precede deployment.

**MEASURED — repaired-source Spark window, 2026-11-16:** The canonical supplied-event regression now passes unchanged, as do canonical sampled entropy and seventeen of nineteen device cases. The next test stopped on an obsolete proposal-count assertion: actual28 equals two queries times the approved final-call14draws; old80 incorrectly reused matching-only40. The supplied-inventory and ontology test callers now use `output_draws(call)`, verify every call index, and additionally require the full160proposal budget. Production code, independent numerical oracles, tolerances and matching40 are unchanged. The old trainer/timers were restored13:18:40CET; native/public/authentic execution and deployment are still pending. See `H034-spark-cuda-query-window.json` and `H034-spark-proposal-count-correction.json`.

## 14. Intrinsic circuit dual-flow revision — 2026-11-16

**READ FROM A SOURCE — owner scope:** After questioning circuit AdamW and inherited full-support rationale, the owner said “ok make the suggested changes”. The preceding recommendation was paper dual-flow for intrinsic circuit parameters, neural AdamW for neural generators, with task variables/EMPTY/supplied constraints/canonical aliases, shared document latent and revisable Gaussian12 retained. This is not approval to change the loss, fixed source geometry, open inventory or master-state support. The intermediate Gaussianv10 circuit-AdamW candidate was held before any service actuation; it is not the deployment candidate.

### Parameter classification and exact selected optimizer

**READ FROM A SOURCE — S2 §3 Eq.(9), §4 Eq.(10)/(11), App.F.2/G and current parameter map:** Intrinsic parameters are only the 64-way initial mixture \(a\) and the shared64×64 transition rows \(W\). Store normalized finite log weights in `initial_log_weights` and `transition_log_weights`, not unconstrained logits updated by Eq.(9). Runtime relation/endpoint projection matrices, contextual gates, shared-document root generators and the remaining denoiser/encoder modules remain neural AdamW. Their signed matrix entries are not categorical PC probabilities. Dynamic source pointers and open relation inventories motivate retaining these neural leaf generators; this is a task-specific representation, not a literal reproduction of the paper's persistent vocabulary-sized \(\pi_n\) tables. No new intrinsic leaf table or top-k computation is introduced.

**READ FROM A SOURCE — selected configuration:** Use exact Eq.(9), \(\alpha=0.05\), \(T=1/\rho\), no momentum, no EMA, no circuit weight decay. Here \(\rho\) is pre-update intrinsic base-chain generative reach: \(d_0=a,\ d_{e+1}=d_eW\); initial-row reach is1 and tied transition-row reach is \(\rho_i=\sum_{e=0}^{3}d_e(i)\). Sum all four uses, not their average; do not multiply this intrinsic-chain preconditioner by document slot count. This is a declared tied-parameter/base-chain convention, not contextual posterior occupancy or a learned/EMA statistic.

**GUESS — starting step size, not a reproduced experiment:** Codpula Table5 reports a joint-SDAR “EM step size”0.05, while its shared settings report Anemone momentum0.9 without a complete dual-channel implementation formula. PyJuice interpolation0.05 can correspond to Eq.(9)alpha1/19 rather than0.05. The selected Eq.(9)alpha0.05 is explicit and unclaimed as optimal for extraction; no momentum extension is invented. The first CUDA updates measure validity/cost, not a quality advantage or complete paper-experiment replication.

### Canonical positive and negative channels

**PROVEN — derivation and H036 FP64 reference:** For fixed neural outputs, actual contextual transitions are
\[
 P_o(i,j)=\frac{W_{ij}\exp g_o(i,j)}{\sum_jW_{ij}\exp g_o(i,j)}.
\]
The final initial mixture under document root \(z\) is
\[
 r_o(z,k)=\frac{a_k\exp[h_o(k)+\delta_o(z,k)]}
                  {\sum_k a_k\exp[h_o(k)+\delta_o(z,k)]}.
\]
The nested initial softmax cancels algebraically; flow extraction uses this single effective row normalization. Adding a redundant base softmax or arbitrary equal terms to both channels can preserve a signed gradient but changes a finite Eq.(9) update.

**PROVEN — derivation and H036 FP64 reference:** Let \(E\) contain current support/conditioning, and \(N=E\cap A\) the queried canonical event. For \(S\in\{N,E\}\), let \(I_o^S(z,k)\) be posterior initial counts, \(C_o^S(i,j)\) the summed four-edge counts, \(U_o^S(z)=\sum_kI_o^S(z,k)\), and \(V_o^S(i)=\sum_jC_o^S(i,j)\), including the exact nonnegative objective coefficient. Then the ascent channels are
\[
\begin{aligned}
 F_a^+&=\sum_{o,z}(I_o^N+U_o^E r_o),&
 F_a^-&=\sum_{o,z}(I_o^E+U_o^N r_o),\\
 F_W^+&=\sum_o(C_o^N+V_o^E P_o),&
 F_W^-&=\sum_o(C_o^E+V_o^N P_o).
\end{aligned}
\]
They are individually nonnegative and \(F^+-F^-=\partial\log P(A\mid E)/\partial\log\omega\). The negative log-likelihood has the opposite signed gradient. Compute contextual normalizer terms before summing owners/root states. Keep every real slot in a document posterior, including unknown or fully supplied slots, whenever another event in that document is informative. Canonical alias sums and EMPTY's marginalized endpoint chain contribute all latent paths.

**READ FROM A SOURCE — semantic identity convention:** Compile \(E\cap A=E\) to exact zero in both channels after validating conditioning support. Determine this from canonical support/constraint identity, not rounded NLL0, probability1 or signed gradient0. Drop redundant event groups, not document slots. Equal common channels from a redundant query would change the finite update when added to informative terms, so eventless logical documents must contribute zero independently of physical packing.

**PROVEN — Eq.(9) and H036 reference:** For each positive row,
\[
 \omega_i'=\operatorname{RowNorm}\!\left[
 \omega_i\frac{1+\alpha F_i^+/(\rho_i\omega_i)}
                    {1+\alpha F_i^-/(\rho_i\omega_i)}
 \right].
\]
With finite nonnegative channels and positive reach/weights the update is positive and normalized. Zero alpha or two zero channels leaves the row exactly unchanged. A structurally unreachable row with zero channels remains unchanged; nonzero flow at zero reach is invalid, not repaired by epsilon. Use log-add-exp with \(\log\omega+\log\rho\) and \(\log\alpha+\log F^\pm\); no probability floor is needed. Production traces retain log counts rather than logging already underflowed f32 adjoints. The original signed neural VJP remains separate.

### Unchanged objective and neural updates

**READ FROM A SOURCE — exact scalar-chain composition:** Direct documents contribute \((2K/D)Q_{\rm complete}\); the detached completion entropy contributes no gradient/flow. Own documents contribute \((2/D)Q_{\rm observed}\). Unknown partial labels remain integrated. Negative tuple auxiliaries use their existing primitive scalar chain: \(-\log(1-p)\) reverses the event pair with nonnegative coefficient \(\kappa\), including the existing degree-eight rare-event series derivative \(\kappa=\sum_{k=1}^{8}p^k\), not an unapproved replacement by \(p/(1-p)\). Existing source-false group/document normalizers remain exact. Coefficients are carried as log reward/penalty seeds so rare terms are not silently erased by an intermediate exponential.

**READ FROM A SOURCE — zero intrinsic paths:** Coverage uses neural token logits before the circuit; the alias/entity linker uses source neural features; duplicate circuit features and evidence candidate probabilities are already detached. These auxiliaries therefore have zero intrinsic channels but retain their current neural scalar losses/gradient treatment. No new detach or omitted loss is introduced. Accumulate un-clipped channels across physical microbatches under the existing logical-document normalization, then make one pre-update Eq.(9) step. Preserve the old global neural clipping membership/scale using intrinsic legacy-logit gradients for norm accounting only, remove their Adam ownership, apply unchanged neural AdamW and the independently prepared intrinsic update transactionally.

### Native ABI, evidence and remaining admission

**READ FROM A SOURCE — checkpoint ABI:** Current model is `multilingual_semantic_relation_gaussian_soft_diffusion_z16_v11` with `codpula_eq9_base_td_reach_alpha005_no_momentum_neural_adamw_v1`. Migration format `dre-gaussian-soft-diffusion-migration-2` records intentional historical-logit→normalized-log-weight transformations and retained IDs, deleted intrinsic Adam entries, and exact retained neural tensors/moments/clocks/progress. New Gaussian parameters still receive fresh IDs/zero moments/local clock0. A checksummed `optimizer_inventory.json` records every model parameter and actual neural Adam ownership; truthful entire unused-neural absence is distinct from partial/deleted recorded trained state. No circuit momentum state exists. Selection metric identityv2 remains because optimizer choice does not redefine evaluation.

**MEASURED — cheap prerequisite, not runtime proof:** H036's independently reviewed FP64 tier passed9/9 with childexit0. Maximum individual-channel/component error was \(1.7764\times10^{-15}\), absolute-mass error \(2.2204\times10^{-16}\), signed finite-difference error \(2.6663\times10^{-10}\). The four-state hand oracle has event mass81/512, channels11/8 versus9/8 and1/8 versus3/8, and Eq.(9)alpha0.05 updated A-row entries2193/8404 and2009/8404. Coherent supplied pairs reject crossed combinations while EMPTY bypasses positive endpoint restrictions. The first run's nine mathematical passes were not overall admission: receipt hashing failed and is retained as negative evidence before the mechanical typed-array repair. See `H036-reference-checks.json` and `H036-reference-first-failure.json`.

**READ FROM A SOURCE — execution separation:** The CPU reference injects tiny log-flow values and explicit identity metadata; it does not prove production flow extraction, identity detection, Rust/device precision, neural optimizer preservation or mixed-checkpoint resume. Those require the separately registered affected-path CPU and Spark CUDA checks, actual latest-production conversion/update/save/resume/twelve-call extraction and paired native54 reporting before the eventual cutover. Previously completed H034/H035 evidence is reused only for unchanged relevant paths; no automatic full-suite rerun or local Vulkan investigation follows. Source compilation, finite smoke losses and a normalized circuit do not establish a correct learned posterior, reduced self-reinforcement or improved quality.

### Recorded negative refinement evidence

**MEASURED — existing completed report, not a new experiment:** The superseded Gaussian12 circuit-AdamW candidate `617819c`, native54 checkpoint7680 after two actual warm-start updates, recorded proposed-entity F1 \(0.5529954\to0.4753363\): last-minus-first \(-0.0776591\), or **−7.7659 percentage points**, with recorded paired95% document-cluster bootstrap interval \([-0.1146922,-0.0361901]\) over53 canonical clusters/54 documents (2000 samples, seed20261016). TP/FP/FN changed120/27/167→106/53/181. Fixed-target mean gold log probability worsened−4.6395027→−4.8211517; its recorded difference interval crosses zero. Evaluation took457.5483s; the validation row records no peak memory. Source: `dgx-christos:/home/christos/dre-scratch/triplet-runs/gaussian-soft-diffusion-20261116-617819c/run/metrics.jsonl:6`; structured evidence is `experiments/results/H035-completed-adamw-native54-negative.json`.

**MEASURED — interpretation:** This is harmful refinement in that checkpoint, not useful refinement or quality success. The newer `0afb955` partial evaluation does not erase this completed earlier result. Original K4 checkpoint7680's separately recorded F1 \(0.547945\to0.566524\) is context, not a paired training comparison. Reported candidate update costs81.845s warm/226.165s cold and69.63GB peak refer to updates, not validation. **GUESS — historical expectation before H037:** the approved intrinsic dual-flow revision could behave differently. Its subsequently completed7905 report is recorded in §15 and also shows harmful proposed refinement; the deployed7925 candidate's evaluation was cancelled, not passed. No new bootstrap, evaluation, objective change or quality gate follows from recording these facts.


## 15. Actual Spark deployment — 2026-11-16

**MEASURED — cutover:** At22:08:12CET the existing `dre-shared-scorer-20261101.service` became active with PID2266916/NRestarts0, running committed source `2270f0056bef1647c4bf3e44ff3b65af4dcca40b`. Its CUDA `prod_train` SHA256 is `a8f23e8b72f6b08369133126df16d7e316fb4ec4fde0e407950cec66160da4cb`. Runtime source was frozen before the later documentation/admission commits; no metadata commit is represented as rebuilt model source.

**MEASURED — saved state and immutable source:** Original production next_step7923 was converted only into `/home/christos/dre-scratch/triplet-runs/gaussian-soft-diffusion-20261116-2270f00-source7923-20261116T204301Z/run/latest`, then actually trained to7924 and strictly resumed/trained to7925. The service starts this saved7925 state, not stale7905. At cutover its model SHA256 was `f152c84ce73a82930d6dcf9c29f10a15a50e4e9b5fe0852b69c4693628d36814` and manifest SHA256 `c36fe3e7269cc6da433090edfaf0fcff181b3ab28f4125cbac1c8a313123a8a3`; original member hashes were rechecked unchanged before admission. Migration preserves neural weights/Adam/cursor as specified and intentionally transforms the two intrinsic PC tensors/removes their Adam state.

**MEASURED — admission before actuation:** `/home/christos/dre-scratch/gaussian-cuda-build-20261116/artifacts-dual-flow/H037-operational-admission.json` was written before switch, SHA256 `ff495206d41a6b671381f504d1f4fd04f2cb65bba7e975fbb1944895ba27e2ac`; its exact content is tracked in `experiments/results/H037-operational-admission.json`. PASS applies to completed correctness/continuation and the explicit immediate-deployment instruction. Current native54 is CANCELLED, not PASS; no quality SURVIVES is asserted. Deployment receipt SHA256 is `c908e1f19d0446ce7ed7e187d7a55ec5b7154e8ef165a6300f77555b1804a5e4`.

**MEASURED — continuation costs, not a paired benchmark:** Converter wall18.2102s, first actual train command646.8545s, saved-resume command455.8957s, raw twelve-call extraction14.8949s. Recorded optimizer-update times were624.3189s and435.6651s for8163/8143 tokens and87/50 logical documents; finite losses9256.9156/9182.3207 and gradient norms15055.5584/20222.7571. CUDA allocator lifetime peak committed bytes were71,587,557,888 and76,924,066,304; live committed after each update was3,156,588,544 and2,101,721,088, not physical unified-memory usage. The existing original20-update reference median was51.4656s, with different data/objective and no matched timing experiment. These measurements do not demonstrate a cost or quality gain. Successful build receipt records release430.66s and test compilation603.09s; outer build-job wall time also includes other work.

**MEASURED — quality limits:** The completed earlier dual-flow7905 candidate proposed F1 fell0.5382831→0.4807256, paired difference−0.0575574, recorded95%CI[−0.0872240,−0.0217301],53 document clusters. Provided42 eligible records fell0.5971014→0.5722222, difference−0.0248792, CI[−0.0726889,0.0364590],41 clusters; all twelve pre-existing shared-span skips remain explicit. These are different modes, not a treatment/comparison pair. The source7923 evaluation was stopped for immediate deployment and supplies no completed current-candidate quality result. No new evaluation or step sweep is inferred from deployment.

**READ FROM A SOURCE — exact rollback differential:** `e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d..2270f0056bef1647c4bf3e44ff3b65af4dcca40b`. Revert this range, rebuild and use the existing unchanged original checkpoint if needed; no additional rollback artifacts or parallel old implementation were created. Ordinary new checkpoints and the existing historical read-only verification copy are retained.


## 16. Review repairs requested after initial cutover

**READ FROM A SOURCE — owner2026-11-16:** “when as soon as the reviews all land fix and then deploy”. The initial Gaussian12/intrinsic Eq.(9) trainer continued while these focused corrections built outside its GPU window; §17 records the completed replacement. No new objective, optimizer, capacity, step budget or performance redesign is included. The negative-only completion concern is a documented surrogate/completion-bias limitation, not a confirmed invalid-bound defect or an instruction to alter the loss.

**READ FROM A SOURCE — canonical probabilities:** Endpoint fields have independent legal source domains. An increasing raw span can therefore have a legal reversed-token alias when source covers overlap. `pointer::span_endpoints` now retains the complete Cartesian product; `coherent_span`, GPU proposal validation, raw-event alias contraction and supplied-circuit domain checks no longer add token-index order. Each endpoint must still belong to the document and have a legal byte; raw spans remain increasing, source-grounded and inventory-checked. For two identical covers the canonical two-role event sums sixteen address events, not nine. Restricting the normalized circuit to token-ordered pairs was rejected because it would change the law instead of repairing its canonical pushforward. Raw scoring, matching, training targets and the public supplied-entity converter share these aliases.

**READ FROM A SOURCE — D9 serialization:** Production validation retains the original optional `DocumentGoldLikelihood` and serializes it through the existing full document report alongside unchanged reduced diffusion curves, under identity-bound `gold_likelihood_documents`. Fixed target triples/slots/events/hashes/traces and unavailable reasons are preserved; selected output rows or aggregate target counts are not substituted for that evidence. Checked diagnostics without likelihood explicitly report unavailable. Likelihood metadata now describes positive and conditional EMPTY document-event losses with document-mean weighting, not obsolete target-count normalization.

**READ FROM A SOURCE — strict resume integrity:** Discovery still uses the ordinary content-metadata cache, but accepting a loader checkpoint now hashes the actual bytes of every opened training shard independently of path/size/mtime cache hits. Those same verified handles are reused for pending records and committed streaming positions. This prevents a path replacement between hashing and opening the reader and detects equal-size, restored-mtime content changes. One sequential byte pass per training shard is the intentional resume cost, not a full corpus reparse. Concurrent modification of already opened supposedly immutable training data is not made safe by a one-time checksum.

**READ FROM A SOURCE — focused verification:** `experiments/results/H037-review-repairs.json` records thirteen pure CPU identities, four affected Spark CUDA identities and current-model/public supplied-alias extraction plus actual continuation/save. Independent source review found no remaining concrete defect in the three repaired slices after the supplied-circuit ordering assertion was also corrected; that is not execution proof. No unaffected46-case rerun, v9 roundtrip, quality sweep or additional evaluation is required. Replace the same service only from the then-current new-model saved checkpoint, preserving data/optimizer/cursor and indefinite cadence; record actual repaired source/binary identity, finite update/save and any available normal paired quality separately.

**MEASURED — first-update concern at the initial cutover:** At22:26:19CET,18m06s after service start, the original2270f00 new-model process still had no new finite update or saved cursor beyond7925. The actual child2266921 owned63,465MiB CUDA memory and used167%CPU. A single read-only stack at22:20 showed real objective/rollout/canonical event dual-flow `Trace::finish`, waiting on Fusion tensor-drop submission while its worker processed reduction fusion. This establishes the sampled training phase, not successful convergence or proof against a busy stall. No repeated debugger polling, performance patch or timing-success claim follows; preserve this negative latency evidence and report the actual first completed update when observed.

**MEASURED — subsequent actual progress, not cost success:** The initial2270f00 service completed and saved step7926: finite loss8759.2830, gradient norm14548.0583,1876.6272s for8176 tokens/188 logical documents, or31.28minutes. The saved manifest SHA256 is `dd0456d6298280df235070bdb6e56efe6303452c57445bbdcb43ef762a73e636`; service remained active/NRestarts0 with matching timers and unchanged original checkpoint. This establishes slow completed progress rather than a permanent stall in that first update, not an acceptable-cost conclusion. CUDA allocator lifetime peak was66,352,120,832bytes and live committed3,156,588,544bytes. No normal native54 had yet been observed. Exact initial-deployment/continuation evidence is `experiments/results/H037-initial-deployment-observation.json`; that initial receipt alone did not establish the repaired revision's execution, which is recorded below.


## 17. Repaired production revision and saved continuation

**MEASURED — current deployment:** At23:47:09CET on2026-11-16, source `6a059f3eaf6fa3770836216209ce69c0b540003e` replaced the same production service, continuing the existing nativev11 new-model bundle at saved cursor7933. There was no historical-v9 conversion, checkpoint copy, parameter reset or change to the current run/options/data. The CUDA binary SHA256 is `98b9245a36e9b6526438f20f72299b84192fa83647a18a41ccf4f4c193692dcf`; deployment receipt SHA256 is `633d1463daba259b3ff2f328d8eaab84e9ba78d42ba4f5bb78f89cb89c217bd3`. Run root remains `/home/christos/dre-scratch/triplet-runs/gaussian-soft-diffusion-20261116-2270f00-source7923-20261116T204301Z/run`; its2270f00 name identifies its original migration, not the current executable.

**MEASURED — focused correctness, no broad rerun:** All13 CPU identities and4 actual Spark CUDA identities passed1/0/0 each on the exact repaired build. The full sixteen-address canonical probability/VJP check took12.0296s; supplied all-four/reversed-only normalization1.9487s; unchanged nonoverlapping behavior2.1833s; raw canonical dual-flow/neural integration19.0008s. CPU serialization preserves original fixed targets/events/hashes/slots/traces/unavailable reasons, and actual file-I/O regressions reject every changed shard even with original size/mtime/cache while preserving unchanged nonzero-cursor/pending resume. Three independent narrow source reviews found no remaining concrete defect after the supplied-circuit order check was also repaired; they are not execution evidence. Unaffected prior30CPU/13CUDA/2native/1authentic/public evidence retains its original execution identities, not fresh6a labels.

**MEASURED — executable model surface:** Actual public `extract --entities` ran all12 calls on the current7933 native model and the UTF-8 input “שׁ x”, with two supplied mentions, unchanged source/token IDs and unchanged checkpoint member hashes during the read-only command. It took98.3146s including load/cold execution, not an extraction-only microbenchmark or a comparison with earlier proposed-mode ASCII timing. No gold labels or quality evaluation were added. Records are `experiments/results/H037-review-repair-checks.json`, `H037-review-repair-public-smoke.json` and the pre-actuation `H037-review-repair-admission.json`.

**MEASURED — actual new update/save:** The repaired process completed and saved7934, loss8742.6861 and positive gradient norm15378.6324, in649.6722s for8112 tokens/52 logical documents. Its saved manifest SHA256 is `7ef7b60c97b3ddcbca3a07042102bfa3e4aed3b79bf11dc960297c5ebd75ff72`. At23:59:32CET the same service was active/PID2394962/NRestarts0, both matching timers were active, scheduler/heartbeat pointed to the repaired source and current run, and the original pre-migration manifest remained unchanged. This is actual strict native continuation with the repaired loader/circuit and existing Eq.(9)/neural AdamW policy, not a theoretical or reference-only PASS.

**MEASURED — cost and remaining measurement limits:** Repaired update CUDA allocator peak committed78,004,250,112bytes/live committed2,101,721,088bytes; these are not physical unified-memory measurements. The post-update observation recorded GPU utilization95%, while `nvidia-smi` total/used memory was unavailable. Release build1283.35s, library test compilation1015.28s, integration compilation975.31s; outer job3318.12s, outside the GPU lock. The old20-update reference median51.4656s and the initial31.28-minute update have different batches/objectives and are not matched comparisons. Throughput remains a concern, not a demonstrated benefit. Public-extraction peak memory was not recorded. No repaired native54 quality row had yet been observed; historical harmful paired results and all twelve provided skips remain recorded, with no new evaluation, step sweep or improvement claim.

**READ FROM A SOURCE — final evidence and rollback:** `experiments/results/H037-review-repair-deployment.json` records actual source/binary/build/admission/current-model continuation, all live update/memory/timer evidence and measurement limits. The exact current rollback differential is `e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d..6a059f3eaf6fa3770836216209ce69c0b540003e`: revert it, rebuild and use the existing unchanged original checkpoint if needed. No additional rollback bundle, old unit/config/directory copy, dormant code or flag was created. Normal indefinite training and validation continue.


## 18. Exact alias-flow throughput repair — 2026-11-17

**MEASURED — localization, not speedup:** Current6a updates7949–7968 took109.45–1743.46seconds at approximately8k tokens, with13–200 logical documents;650seconds is not a steady-state baseline. Existing nested, unsynchronized `clean_target` host-wall scopes included423.9861 of502.8723seconds in one update. A single twelve-snapshot sample found the main thread in `Trace::finish` teardown throughout, the Fusion worker consuming22.1CPU-seconds in26seconds with eleven reduction-fuser stacks, and GPU utilization zero throughout that interval. This localizes CPU graph work, not its removable share. Unsupported PMU sampling is retained as negative prerequisite evidence.

**PROVEN — partition identity; runtime equivalence pending:** Alias alternatives form disjoint, nonempty groups. For alternative a in group g, the former reverse fan-in contains one finite responsibility `ell[a] - logsumexp(ell[group g]) + adjoint[g]` and exact log-zero from every other group. Gathering that group's output and adjoint therefore gives the same result independently for both nonnegative channels. The implementation preserves stable per-group forward reduction order and all later intrinsic initial/transition reductions, local normalizers and four tied uses. It replaces only the detached alias-union trace and its sparse reverse expansion; attached neural likelihood and gradients are not redesigned. Pure FP64 checks cover52 channel cells with maximum error0, including absent support and log probability−1000; they are not CUDA/model proof.

**READ FROM A SOURCE — dimensions and verification:** Alias-parent width is currently1 before document-root expansion; root_states16 is separate. Structural reverse output cells change from `2*G*A*W*S` to `2*A*W*S`, not a measured allocation, kernel time or speedup. H040 requires actual native dimensions, focused Spark CUDA forward/parent/four-channel identities, all pre/postclip neural adjoints, post-model/Adam values and exact loader/RNG/cursor comparison. Its diagnostic input freezes current native7973 weights/optimizer and recovery journal; only copied managed paths are relocated, full-width numbers retained and copied manifest hashes renewed. The production source remains immutable.

**GUESS — original benefit hypothesis, not an admission:** Less sparse reverse graph construction should reduce real update latency; no speed factor is established. H040 originally registered warmup1 plus three measured updates per arm and representative operation measurements; **that execution requirement was explicitly superseded before either loop ran**, not passed. The owner said “you are being unsensibly, what if the comparisons fail, we can not cycle throught that”. The current procedure finishes only the existing single baseline and single candidate native verification, compares every saved gradient/four-channel/post-state/inventory/data identity unchanged, reports instrumented timing as provisional, then safely resumes or deploys the current live checkpoint and observes one actual update/save. A first mismatch is retained and restores safe production immediately; no automatic retry, extra full update, timing-significance loop or quality gate follows. See `experiments/results/H040-owner-scope-amendment.json`.

**READ FROM A SOURCE — whole-update scope:** The owner also said “please do tackle every bottleneck at once not \"next one\"”. Alias partition is one demonstrated component, not a complete throughput solution. Existing whole-update profiles, phase records and counters now support parallel read-only inspection of neural attached/backward work, host construction/fusion/allocations, device math/indexing/launches, and input/optimizer/checkpoint costs. Nested and asynchronous timing is explicitly non-additive and unaccounted time stays unknown. Subsequent nonconflicting evidence-backed fixes are integrated together, not per-slice full-run experiments; production is not kept paused for that broader inspection. No K12, loss, support, gradients, clocks or data change is authorized by this performance work.


## 19. Consolidated whole-update exact redundancies — 2026-11-17

**MEASURED — existing cost map, not an additive GPU profile:** Update7965 contains424s/2 clean-target calls,20.4s source-false work including20.0s event evaluation,20.5s encoder backward and9.19s/16 prefix calls. The196-document update7961 contains1475s/7 clean-target calls,106.7s source-false work and59.7s encoder backward. These nested, unsynchronized host-wall scopes overlap/defer work; checkpoint and validation are outside update timing and residual time is not assumed free. The existing source maps and the single stack sample motivate the package, not isolated per-mechanism speed estimates.

**READ FROM A SOURCE — one implementation package:** The detached trace now caches its immutable normalized transition expression once, and shares stable owner grouping across the four tied transition uses and both channels. A host-proven whole-zero reward/penalty is absent rather than a live all-log-zero cone; conservative `Some(all -∞)` remains a reference. Whole direct/own absence is proved by the same document/draw predicate that originally writes nonzero coefficients, not by GPU readback, rounded loss or per-document query filtering. Even both absent coefficients preserve the original scalar query, AD, roundoff and metric path. Opposite local-normalizer contributions remain separate; Eq9 is never reconstructed from a signed gradient.

**READ FROM A SOURCE — compiler and attention reuse:** An accepted existing/new-block fusion trial supplies the exact committed fuser state, rather than repeating the same fallible acceptance. Existing outer candidate reuse is retained. Selected plan, operation order, failure state, layout and bindings must match the test-local old execution exactly. Attention computes the original ordered FP32 correction `dot(gradient, output)` once per query/head for its local/relay adjoints; original masks, layouts, padding/nonfinite isolation and Q/K/V gradient expressions remain. Auxiliary storage is F32 `[B,H,T]`,655360bytes at8192tokens/20heads, plus a linear launch; no measured speed or peak-memory improvement is asserted.

**READ FROM A SOURCE — training and saved state:** Immutable relation tokens/layout/constants are prepared once per logical update; neural encoding and backward retain every original per-microbatch RNG position and accumulation order. Unused evidence-only source projections are lazy. Identical positive-only diagnostics reuse an existing scalar, other metric-only queries are detached, and duplicate regularization requests only the exact relation marginal when any host weight is active. Checkpoint save reuses the same computed optimizer digest and serialized model inventory, while native training consumes the resume state already strictly validated by the bundle load. No content check, same-open-handle guarantee, serialized format, tensor ID, clock or progress field is removed.

**GUESS — combined efficacy; numerical execution pending:** These are source-demonstrated duplicate-result/construction reductions, not a measured whole-update speedup. The accepted/rejected tradeoffs and single combined focused CPU/Spark CUDA proof set are registered in `experiments/results/H040-whole-update-plan.json`. No per-component full model replay, warmed loop or quality evaluation is added. Actual current-checkpoint update/save/resume and observed production latency remain required after the one combined build. Unaffected H033/H034/H037 evidence is reused, never relabelled new execution.

**READ FROM A SOURCE — changes deliberately not made:** Relation encode-once/update or filtered attached queries would change VJP summation and shared-root/roundoff paths; immutable metadata caching does not. Holding attached source banks through prefixes adds four `[B,T,H]` tensors and an AD graph with unmeasured peak cost; lazy unused evidence work avoids that expansion. Ordinary packed-prefix pooling does not preserve interior-union masks, nonfinite isolation and cancellation. A new posterior/logadd reduction kernel is not justified merely because necessary compensated pointwise expressions exist; replacing their reduction/mask/rounding path is outside duplicate-result reuse. None of these alternatives is silently substituted.


**MEASURED — first production attempt did not establish continuing success:** The alias-only revision completed7992 with finite loss/gradient in264.3967s for53documents/8091tokens, but normal native54 proposed evaluation stopped after50 completed documents with asynchronous CUDA status700. The error surfaced in a state read; the originating writer is absent from the truncated dependency record. The checkpoint remained7991. This is neither a quality failure nor proof that alias trace changes caused corruption; the ordinary validation likelihood path does not execute that trace. The failed process is not automatically replayed.

**READ FROM A SOURCE — final execution direction and diagnostic scope:** The owner then asked “i dont follow again why dont you try to deploy after all fixes ?”. The current plan is one integrated deployment after focused verification, not serial partial launches. The exact implementation-reverse build exists only for recovery and is not a second model run. One120second Spark compute-sanitizer case exercises the observed ordinary-event cardinalities G19885/A65530/S64/32tiles and G3419/A18524/S64/10tiles, using explicitly synthetic legal CSR membership, rational values, strided tile/cat and unused-output/reuse. A clean result establishes only that case; it does not identify or prove repair of the historical asynchronous writer. No standalone full54 or old/new model comparison is added. Unresolved historical risk must be reported, not silently turned into a successful crash-fix assertion.


## 20. Consolidated focused verification and stochastic comparison repair

**MEASURED — focused identities:** `experiments/results/H040-whole-update-checks.json` records three retained CPU proofs and eighteen actual Spark CUDA cases. The latter cover separate nonnegative flows and scalar/invalid-event behavior, stable owner lists, tied intrinsic parameters/root gates, ordered attention corrections and affected forward/backward kernels, relation metadata, four fusion-plan/failure-state comparisons, and relation-only marginal values/VJPs. Two readout fixtures initially admitted incorrectly on NdArray use GPU-only `domain_leaf`; their assertions, oracles and tolerances are unchanged on CUDA. Completed CPU cases were not rerun. The captured-scale synthetic ordinary-event sanitizer case passed in1.402seconds with zero memory errors; the historical asynchronous CUDA700 writer remains unidentified.

**READ FROM A SOURCE — stochastic input error, not a model-gradient repair:** `LearnedOutputMlp` has two training dropout layers at probability0.1 (`learned_output.rs:24–34`); the same-entity linker uses this MLP (`same_entity.rs:288–294,434,497–513`) and reads FINAL source features. The old gradient-comparison fixture seeded once before model creation, then executed streamed and retained graphs consecutively. Those executions differentiated different dropout realizations. For a fixed mask m, the comparison is between derivatives of the same conditional loss L(x,m); different masks need not have equal loss or derivative. Resetting the same device RNG immediately per test execution matches this input without disabling dropout, changing the objective, or altering production RNG continuation.

**MEASURED — attribution retracted after a causal check:** A frozen pre-package executable reproduced the exact original mismatch0.024409108 versus0.022846326. Split probes found bit-identical encoded banks, relation vectors, H2 cache, all four priors, head hidden states and main event losses; only attached auxiliary loss and the direct FINAL route differed. The prior route matched within8.94e-8 and both component sums reproduced the original total exactly. With matching dropout draws, the same original regression passed both relation inventories in26.895seconds: forward loss became bit-identical, FINAL VJP error was at most2.384e-7, EARLY error at most2.98e-8, and all original1e-3 source/parameter-gradient assertions passed. The earlier model-gradient-defect attribution is retracted. No missing production gradient was demonstrated or changed; the repaired test compares the same random function. All temporary probes, tensor retention and diagnostic printing were removed after this proof.

**GUESS — combined cost benefit remains unproven:** Focused correctness does not establish warmed whole-update speed, acceptable memory cost or quality improvement. The original repeated timing criterion remains superseded, not passed. Final source/test cleanup was compiled without rerunning completed cases; the exact current-source receipt separately identifies retained runtime binaries and the proof binaries actually executed. The preactivation requirement was one current-service strict resume from durable7991, finite update and normal save; §21 records its actual completion and first-update cost. No additional quality run or old/new full update was introduced.


## 21. Integrated production activation and actual saved outcome

**MEASURED — deployed and durable:** At12:17:25CET on2026-11-17, source `209765ecb641764d878a846989cc7a1e92983125` replaced the same indefinite training service, strictly resuming the existing nativev11 checkpoint7991 without migration or parameter/optimizer/data/RNG reset. The CUDA training executable SHA256 is `a4731befd28e277804fdd35dcd834c4084426ccaacbd4fd7e2404ee2f892e4c5`. The final receipt explicitly identifies unchanged runtime71 release binaries, later test-only proof/cleanup sources, and the actual proof binaries executed; a cached release check is not described as a new full compile. By12:28:45CET the same service was active/PID3225420/NRestarts0, both matching timers were active, and7992 was durably saved with manifest SHA256 `9222115ccac8b176b9fff747b0a9433a52a88ba219df58dd40f30165069d90c8`. The original checkpoint manifest remained unchanged. Actual initial resume, update and save executed; no additional post-save restart was added.

**MEASURED — cost, without an additional speedup claim:** The new7992 update used53documents/8091tokens/3physical microbatches and took313.4749seconds, with finite loss1568.7538 and gradient norm3402.5955. Peak CUDA allocator commitment was78,121,786,880bytes; physical GB10 unified-memory usage was unavailable from `nvidia-smi`. The historical alias-only first7992 update took264.3967seconds and peaked at79,852,122,624allocator bytes. Thus this integrated first update was49.078seconds slower, not an additional demonstrated gain. Their cursor and recorded aggregate workload agree, but cache/JIT/startup histories are not matched. Existing unsynchronized nested rows show encoder14.81→29.22s, encoder backward44.25→59.18s, head backward34.50→43.42s, source-false34.48→27.86s, and prior backward10.40→14.84s; these are non-additive host-wall observations, not causal kernel percentages. Readback calls fell175→169. The earlier single same-input instrumented alias comparison observed2277.86→429.90seconds with full saved numerical equivalence; it is distinct from the unproven integrated additional gain and the superseded warmed-repeat criterion. No new profile, benchmark loop or model run was added.

**MEASURED — absolute quality is lower despite positive current refinement:** Existing receipts verify the same54 occurrence multiset by source/language/id/record hash,53canonical clusters,287gold targets,15616slots, proposed mode, metric scope and candidate-policy identity. Occurrence order differs. The following are per-call readout F1 values, not the separate final selected-output score:

| Checkpoint / source | First call1 F1 | Last call12 F1 | Paired last-minus-first, recorded95%CI |
|---|---:|---:|---|
| Historical7905 / `2270f00` | 0.538283 | 0.480726 | −0.057557 [−0.087224,−0.021730] |
| Current7992 / `209765e` | 0.148387 | 0.307692 | +0.159305 [+0.080516,+0.247314] |

**MEASURED — interpretation and target likelihood:** Current refinement benefit is positive within this checkpoint, but current absolute first and last F1 are substantially below the historical7905 values. Different checkpoints, weights, training history and executable source prevent controlled attribution to the performance revision; this is not a quality-improvement result. Current fixed-target gold logP changes−8.690159→−8.831739, a worsening of−0.141580 with recorded95%CI[−0.364954,+0.103506], so that within-trajectory worsening is uncertain. The normal54-document evaluation completed in282.640seconds with all12call rows, fixed287targets and zero unavailable likelihood documents. Its final selected-output score0.319328 is separate from call12 readout F1. No new evaluation or bootstrap was run; prior harmful-refinement evidence remains preserved.

**READ FROM A SOURCE — receipts, remaining risk and rollback:** `experiments/results/H040-whole-update-deployment.json` records the exact activation, full proof paths, saved cursor, phase observations and existing-quality comparison. The actual normal validation record is preserved byte-for-byte as remote `artifacts-integrated/normal-native54-7992.json`, SHA256 `4dd0c0d2afc32708103048415fe726ae752f7045d3df0fce201001463e749da2`, from production metrics line87. The historical CUDA700 originating writer remains unidentified; one clean synthetic sanitizer case and this successful full normal validation do not prove its universal repair. Training continues indefinitely with unchanged cadence. Rollback is only the Git differential `e5afc7259774b98fc3ed97a436cdef8b3bdb2d5d..209765ecb641764d878a846989cc7a1e92983125`: revert, rebuild and use the existing unchanged pre-migration checkpoint if needed; no old-unit/configuration copy, extra rollback bundle, flag or dormant implementation.

## 22. Production review corrections — 2026-11-17

Canonical support cardinality is used only to prove a query redundant. An unrepresentable
cardinality now remains informative instead of aborting training; zero/singleton supports
remain exact. Alternatives are indexed once by group in original row order, removing the
group-by-all-alternatives rescan without changing likelihoods or flows.

A stop observed after an update exits directly to the final durable save, before validation,
including evaluation boundaries. Endpoint diagnostic ranks include the legal NONE outcome.
Likelihood bootstrap resamples with zero targets are unavailable, not zero differences;
their omission and actual valid sample counts are explicit. Output duplicate-removal counts
come from the production selector, including raw duplicates and selected learned conflicts.

Unused pointer/EMPTY loss weights are removed and rejected by native config loading.
For existing stopped v11 bundles, run
`retire_unused_loss_weights /absolute/run/latest`
(and `/absolute/run/best` when present) before using the new executable. Build this small
Rust binary with the same CUDA feature set as the trainer. It verifies all checksums,
requires any retired settings to equal one, and serializes through the actual native config
type. This preserves Rust's integral-f64 representation (for example `1.0`, not JSON integer
`1`), which strict native loading distinguishes. It also completes an already-retired config
whose numeric spelling needs canonicalization, rejecting unknown fields or changed values.
Only config/manifest bytes change; tensors, resume bytes and clocks remain untouched.
Historical v9 import performs the same unit-only retirement during its existing conversion.

The actual remote options, recorded resume options and loader config already have
`train_indefinitely=true`, no exhausted shards, and `steps=total_steps=10000`.
No indefinite-policy transition or cursor reset is needed; strict resume checks remain.
These are implementation repairs, not a new objective, RNG, gradient, K12, optimizer law,
quality experiment or step-budget decision. Deployment and profiling receipts follow below.

### Actual deployment and GPU profile

Runtime `44398b1` built on Spark CUDA and switched the existing service on2026-11-17.
The relayed deploy-now instruction cancelled the pre-planned test compilation (exit143);
focused regressions are added but **not run**, not passed. A JS config-retirement attempt
caused an initial strict-load refusal before GPU acquisition. The single supported retirement
mechanism is now the native Rust tool (`d0e27ab`); it canonicalized latest8073 and best7992
without losing tensors, resume bytes or clocks. The trainer binary was not rebuilt merely
to attribute this separate one-time tool. Actual continuation saved8074 with finite
loss14518.5215/gradient36628.3003 in278.966s, then profiling operated only on a copy of8075.

The bounded three-update Nsight capture (`cuda,nvtx,osrt`, no unsupported CPU sampling)
completed normally under a1200s TERM/45s KILL escalation deadline. The production manifest
remained unchanged during the pause; the pre-restart trainer inventory was empty. Production
restarted16:02:53CET and actually saved8076 with finite loss16882.8422/gradient21457.1051,
75.560s/37documents/8173tokens, PID3437588 active/NRestarts0. Both saved indefinite flags
remain true and total_steps stays10000. Exact receipts are in
`../experiments/results/production-review-profile-20261117.json`; raw trace/SQLite and Bun
analysis remain under remote `gaussian-review-fixes-20261117/profile`.

Traced updates8076/77/78 took110.742/186.920/73.196s for37/89/9documents. Across their
370.858s update windows the GPU was busy215.456s (58.1%) and idle155.401s (41.9%);
189 idle gaps exceeded100ms, largest1.479s. There were1,728,788 kernel launches,14,362
event synchronizations,42,013 device allocations and42,012 frees. Traced driver time
was108.747s in launch calls,29.894s synchronizing,28.010s allocating/freeing and25.036s
loading2514modules. These host times overlap and must not be summed. The23,865 GPU
copies consumed only0.254s: transfer bandwidth is not the main cost. Matmul accounts
for52.150s (~24% of kernel time); elementwise/masks44.684s, reductions27.858s,
gather/scatter11.791s and other custom kernels78.692s make up the rest.

Largest individual kernels were `edge_kernel_b2112f33`8.232s,
`select_assign_kernel_f_f32_i_i32_f1fd76da`8.182s and `forward_kernel_0518d59c`6.486s:
there is no single giant kernel explaining the update. Attached denoising occupied157.316s
of host wall (including nested clean-target56.319s/source-false46.650s/head-backward39.443s),
while encoder backward occupied74.175s with63.367s GPU overlap. Nested phase totals are
not additive, and overlap is temporal rather than a causal launch attribution.

Instrumentation matters: the copied-input8076 update took110.742s traced versus75.560s
in the restored ordinary service, with identical loss/gradient norm (~46.6% profiling
overhead). The preceding ten old-source updates had median61.763s and range48.810–288.130s;
the new-source observations were278.966s then75.560s on different batches. This is not a
controlled source speedup or an uninstrumented steady-state timing decomposition.

[INFERENCE] Best next cost targets, not implemented or measured gains: fuse/batch exact
tiny operations to reduce dispatches (estimated10–20% update-time reduction); optimize
encoder backward without changing gradients (5–10%, assuming25–50% phase improvement);
reuse bounded device scratch buffers while retaining the memory guard (2–5%). Estimates
overlap, are not additive and are sensitive to profiler overhead. No objective, RNG,
gradients, K12, optimizer law or quality verdict changes follow from this profile.

