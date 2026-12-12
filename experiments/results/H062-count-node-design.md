# H062: how the relation head decides the number of facts (design, 2026-11-23)

Entry: `experiments/ledger/H062-count-node.json` (registered at `02d1a0e`). Branch `count-node`, from `run-hardening` at `097427f`, with the plan correction `2e93058` cherry-picked; it applied cleanly. `run-hardening` has no labelling-rule code: `src`, `crates` and `experiments/tools` contain no labelling rate, labelling chance or labelling factor.

Owner, 2026-11-23 (relayed by Main): drop the labelling penalty; use the 2026-11-20 freedom, "an mlp that gives a learnable number of facts"; make any rate learnable; then "you can use an mlp to propose the number of facts if you think is sound". The soundness argument is below.

## 1. What others do (search of 2026-11-23, plus the 2026-11-20 scan)

What I read: abstracts only, except Gharib et al. (abstract and introduction).

- **(a) A count head beside a set or sequence model.**
  - Rezatofighi et al., AAAI 2018 ([arXiv:1709.04093](https://arxiv.org/abs/1709.04093)) learn a set's cardinality law and its element law together.
  - Gharib, Murena, Klami, TMLR 2025 ([paper](https://helda.helsinki.fi/server/api/core/bitstreams/41671c5d-116e-4d6f-91c7-e0dc8e7d42f9/content)) improve single-positive multi-label learning with cardinality information. The levels are a maximum, a cardinality distribution, or exact per-instance counts. With only a distribution, they estimate per-instance counts from the model's outputs.
  - In both, the count is taught by data whose count is known, or by a known count distribution. Neither learns the count from partial labels alone.
  - Rossi et al. 2026 ([arXiv:2603.06123](https://arxiv.org/abs/2603.06123)) find that a diffusion model's prompt representation predicts the output length.
- **(b) Positive-unlabelled learning with a learned rate.**
  - Bekker and Davis 2018 ([arXiv:1808.08755](https://arxiv.org/abs/1808.08755)) learn the labelling mechanism by EM. This needs an assumption: labels selected at random given some attributes.
  - Garg et al., NeurIPS 2021 ([abstract](https://proceedings.neurips.cc/paper/2021/hash/47b4f1bfdf6d298682e610ad74b37dca-Abstract.html)) estimate the class prior with guarantees only when a small subset of positives can be cleanly separated, which acts as an anchor.
  - The scan's SSR-PU and P3M take the prior as given; P3M is robust to a wrong one.
  - Effland and Collins (scan f) fix an expected ratio taken from known data.
  - In every case something outside the partly labelled data anchors the rate. That matches H055 tier 0: on partial documents alone, the rate and the length trade off at 0.021 nats per document.
  - Jacob et al. 2017 ([arXiv:1708.08719](https://arxiv.org/abs/1708.08719); search result only) is the statistics name for keeping a reliable module free of a misspecified one: "cutting feedback".
- **(c) A length or count variable in masked or discrete diffusion.**
  - Three choose the length at decoding without training it:
    - Zhan et al., EMNLP 2026 ([arXiv:2608.22274](https://arxiv.org/abs/2608.22274)) pick the canvas length by entropy;
    - ρ-EOS ([arXiv:2601.22527](https://arxiv.org/abs/2601.22527)) adjusts the length from the density of end markers;
    - Rossi et al. (above) crop the canvas.
  - FlexMDM and EFDM (scan d) put the length into the diffusion state. EFDM reports that existence decided jointly with content beats sampling a count first.
  - Nothing found handles a length under incomplete labels.

## 2. Candidates against the current mechanism and the failed charge

Short names in the table: **chain stop** is today's chain stop with per-slot gates. **Charge** is the H060/H061 charge per unlabelled fact. **(i)** is the count node with thinning, its rate learned on known counts. **(ii)** is the count node with no partial gradient (recommended). **(iii)** is the chain stop taught by known counts only. **(iv)** is an expected-count term.

| | chain stop | charge | (i) | (ii) | (iii) | (iv) |
|---|---|---|---|---|---|---|
| Where partial documents push the count | Stop gates (shared network), toward the capacity | Stop gates (shared) and, for SREDFM, per-relation relation-leaf factors | Only κ, through Binom(L; c, π); κ's inputs are detached | Nowhere | Nowhere (stop-gate gradient blocked) | Stop gates (shared) |
| Can count learning change slot content? | Yes (shared trunk) | Yes; measured: true positives 12 → 3 | No (detached input; π scalars) | No | Known-count documents still push the trunk through the gate head | Yes |
| What partial documents teach about length | "At least L", and a pull to longer lists | L / π, but the gradient goes to the wrong place | L / π, if binomial thinning is right | Nothing | Nothing | E[C] near a ratio |
| What anchors a rate | No rate | π fixed from the checked sample | π per source, gradient from known-count documents only | No rate | No rate | A ratio set from known documents and a loss weight (hand-set) |
| Count depends on revealed facts across steps | Yes | Yes | Yes: P′(C∣R) ∝ κ(c)·P_chain(R∣B, C=c), and κ reads the call's pass | Yes, same | Yes | Yes |
| Supplied-entity collapse (H056: mean 112 → 0.6) | Present | Present | Removed (division by P_chain(B, C=c)) | Removed | Present | Present |
| Normalised joint, exact queries | Yes | Yes | Yes | Yes | Yes | Yes (term outside the likelihood) |
| Objective derived from the process | Yes | Yes (with an approved deviation) | Yes on known counts; π cut on partial documents | Yes on known counts; κ cut on partial documents | Gate gradient cut on partial documents | No |
| Code | — | (dropped) | (ii) plus 3 scalars, the stop-child factor on partial documents, the placement-counted (form A) recursion | MLP of about 35k parameters, a per-boundary stop factor, one count pass per call | About 20 lines | One loss term |
| Per-update time | — | — | (ii) plus the form-A recursion on partial documents | +1 forward–backward per document [INFERENCE ≈ +35% circuit time] | ≈ 0 | ≈ 0 |

- **Gain and evidence.**
  - The chain's own law at 8064 has a free mean of 112 against a strict reference of 17.6 (H056-test0-check.md). With supplied entities the mean is 0.6. Every validation list is at 256.
  - (ii) and (iii) remove the cause CountDiagnosis names: partial documents give only continuation evidence.
  - (ii) also removes the supplied-entity collapse, and it cannot touch slot content.
  - (i) adds information from partial documents only if thinning fits. The revised entry does not test this. H055 already found relation-dependent labelling on SREDFM.
  - (iv) repeats H061's path into the content.
- **Measured versus assumed.**
  - Measured: the chain's law, the drift, H061's content loss, and H055's non-identifiability.
  - Assumed: that a count law from about 4,500 known-count documents generalises to all sources. Tier 1 measures this for REDFM and SREDFM only. KLUE and WebRED have no known-count documents.

**Recommendation: (ii).** It removes both failure paths (the drift and content damage) by construction, needs no labelling model, and is a small build. Two things stand in its way: the owner's answer on the cut, and the frozen chain's response to the labelled facts measured in tier 1.

### Composition with the trained chain

- **Reweighting (chosen).**
  - P′(x, C = c) = κ(c | x_t)·P_chain(x | B, C = c), with B the supplied evidence.
  - C(x) is the END boundary of x, so P′(x) = P_chain(x, B)·r(C(x)) with r(c) = κ(c) / P_chain(B, C = c). This is one factor on the existing stop child at boundary c.
  - Normalisation: Σ_x P′ = Σ_c r(c)·P_chain(B, C = c) = Σ_c κ(c) = 1, provided κ is normalised on the document's legal count support (the c with P_chain(B, C = c) > 0 in exact arithmetic). Impossible boundaries are masked (`chain_circuit.rs:591–610`) and END is forced at the document cap (`chain_kernels.rs:512–523`); positive stop gates alone do not establish support.
  - Exact queries: every conditional query is a ratio of two passes with the same base law, the same soft-evidence masks and the same boundary factor. The factor is computed once per call from B and is not recomputed after revealed evidence R is added. A held-row circuit (`chain_queries.rs:441–460, 595–623`) is a different base and needs its own log P(B, C = c).
  - The trained chain is untouched.
  - log r(c) is a difference of log masses formed before exponentiation. A zero denominator is never floored and its document is never dropped. In the saved f64 laws, the supplied prior is exactly 0 at the strict count for documents 931451 and 47146, while 931451's supplied posterior there is 5.73e-170: that is lost numerical information, not an impossible count.
  - Gradient on a document with a known count: with END hidden and other facts R revealed, the count term is −log κ(L) + log Σ_c κ(c)·P(R | B, c). For the chain, the within-count score subtracts ∇ log P(B, c), so a gate that changes only the count gets exactly zero gradient. That includes the scalar initial stop gate and a stop gate equal across states. **Under the reweighting the stop gates do not learn length**; state-dependent gates learn only which content ends at c. Joint training differentiates the normaliser and does not train a cancelled gate with the old stop flows.
- **Forced-count children (rejected).** These are the plan's option B as written: stop weights removed, END after exactly c slots.
  - They drop the trained (1 − s(z)) and s(z) path factors, so the content law changes from what was trained.
  - Under supplied evidence they need a per-c normaliser from the count-bin recursion.
- **Decoder.** Per call:
  1. Compute κ from the call's pass, with detached input.
  2. Run one count pass.
  3. Put log r(c) on the stop child.
  4. Run the existing reverse step unchanged.

  The joint backward sample then draws the count from P′(C | revealed) and the facts given that count.
- **Detaching κ's input.** For a frozen feature extractor this changes only which parameters learn. In joint training a stop-gradient on a changing shared vector is a second cut: even on teacher documents, no count gradient reaches the trunk. This is disclosed, not called exact.

## 3. Contract (D1–D10 and the plan's three true-diffusion conditions)

- **D1, D2, D5, D7:** unchanged. The count is the END position of the fields, existence is still the relation EMPTY, and every unsupplied field stays revisable.
- **D3:** κ reads the soft-masked state's pass, detached. The soft evidence is unchanged.
- **D6:** the same inputs and the same factor are used in training and extraction.
- **D8:** κ is a root sum node of the circuit, not a separate scorer, and normalisation is exact.
- **D9 and D10:** tiers 2 and later report the first and last call, plus time and memory. The added cost is one count pass per call, and one forward–backward per document in joint training.
- **Condition 1** (forward process): unchanged.
- **Condition 2** (normalised denoiser with exact conditionals): holds.
- **D4 and condition 3** (objective derived from the process): this holds on documents with a known count. On partly labelled documents, κ's gradient is cut. This needs the owner's yes, and the design stops there for that part:

  > "On partly labelled documents, the count network would no longer learn even that the list must contain the labelled facts, so only the imperfect counts from the other documents would teach it list length, instead of the full likelihood required by D4 (Codpula Eq. 7)."

  (The critic's sentence, recorded by Main as the owner decision required; it replaces the sentence of the first registration.)

  Tiers 1 and 2 do not need the yes. Tier 2 fits κ on known-count documents of a frozen model; partial documents are not used.

## 4. Open questions

- Are the FullLabelling exports (1,580 documents) in the remote training shards, flagged as known-count? (ii) needs them in training.
- Sources with no known-count document (KLUE, WebRED, others): κ has only shared inputs for them. Should some be fully labelled?
- The teachers identify an annotation standard, not the true count. Re²-DocRED added 29,580 verified triples, +27% relative to the old total; it does not show that 27% of each document is missing. FullLabelling misses facts (about 18%), which biases counts down, and has 9.6% wrong TRUEs, which biases them up. These rates have different denominators.
- Does the receding stop at the decoding frontier (CountDiagnosis §1c) survive when κ decides the count? Only joint training and decoding can show it; the frozen tier 2 cannot.
- Review: H062Critic, 2026-11-23, verdict revise; applied in the revised entry. Tier 1 of the first registration ran before the review; those scores are kept as exploratory (`H062-exploratory-first-registration.json`).

## 5. Alignment pass for the build (2026-11-23, before H063)

Rules: run-hardening `AGENTS.md` "Faithful first" (learned, derived by a stated rule from measured data, or from a paper with citation; nothing hard-coded; an MLP only as an extra adaptation while the model stays a true diffusion; a misbehaving mechanism is diagnosed and fixed, not removed) and the Diffusion contract (D1–D10; D9 first/last table).

| Choice or number | Value | Rule it satisfies |
|---|---|---|
| Count network | κ(c ∣ document), a root sum node | Extra adaptation; the owner allowed an MLP that gives the number of facts (2026-11-20 and 2026-11-23). It stays a true diffusion: the denoiser is normalised, conditionals are exact, and the objective is Eq. (7) on P′ (§3). |
| Law family | Negative binomial, renormalised on the document's legal count support | Derived: tier 1 measured this family against held-out strict counts (H062 test 0). Mean and dispersion are learned. |
| κ's inputs | Source, language, log UTF-8 bytes of the record text | Derived: tier 1 shows these inputs beat source alone (−1.35 [−2.88, −0.06]). The network vector is untested (H062 tier 2), so it is not an input. |
| Hidden layer | None: log μ and log r are linear in the inputs (a one-layer network) | Derived: tier 1 measured the linear form. A hidden width would be a number no measurement sets. |
| κ's initial values | The tier-1 cheap-law fit on the teachers (`H062-tier1-side.json`, uncalibrated), written into the bundle by the conversion | Derived from measured data by a stated rule. The teachers' standard is the training standard, so the fit-half calibration (strict standard) is not applied. |
| Sources with no teacher (KLUE, WebRED) | Source intercept = the teacher-count-weighted mean of the teacher source intercepts; dispersion likewise. These are never updated, since no teacher of theirs exists. | Derived by a stated rule. Open question: no anchor exists for them. |
| κ's optimiser | AdamW with the network group's rate schedule, betas and weight decay | Inherited values, as the plan records them (§A3 "Training-side numbers"); no new number. |
| Legal count support | {c : log P_chain(B, C = c) > −∞} from the base pass | Derived; the critic's normalisation condition. |
| Log space, no floors | Factors are differences of log masses; a −∞ denominator marks an impossible count, never floored | Rule: exactness (D8, condition 2). |
| What teaches κ | Re-DocRED (`exhaustive_source`) and FullLabelling records with `annotation_quality = "known_count"` | Owner's approval of 2026-11-23 (Approved deviations). |
| Partial documents | Event under P′ with κ held fixed | Approved deviation, 2026-11-23. |
| Normaliser gradient | Exact: two extra signed terms per microbatch with the count shifts log q_T − log P and log q_R − log P, whose value is 0 and whose gradient and Eq. (9) flows are ∇ of Σ_c (q_T − q_R)(c) log P_chain(B, C = c) | Condition 3: the objective's exact gradient, not an approximation. |
| Stop gates | Get no count-only gradient under the reweighting; kept and trained by their exact gradient (content that ends at c) | Rule: no removal of a mechanism. Their count role passes to κ. |
| Decoder | Per call, the factor log κ − log P_chain(B, C = c) on the stop child; reverse step unchanged; the joint draw picks the count and the facts together | D5, D8; exact. |
| Pause rule (in the trainer) | Pause before applying an update when (a) any objective value is non-finite; (b) longer or shorter: on the update's known-count documents, the mean of log(E_P′[C ∣ condition] / L) is further from 0 than at the run's first update by more than twice the standard deviation of that quantity over the first piece's updates; (c) wall time per piece exceeds twice faithful-run-4's measured 2,411 s per 12 updates, scaled to the piece length | Derived thresholds (run start value and its measured spread; measured update time). The factor 2 is a stated safety margin, the only free number, recorded as such. |
| Primary reading | Ratio P(labels ∣ C = strict) / P(labels) on 24 audited documents fixed by a record-hash rule | Set by Main; measured at 8064 (median 10^−7.75 over 89). |
| D9 | Four-document table with first call beside last call, after the first 12 updates, at the end, and when the cheap reading changes direction | D9. |

**Main's risk holds at the start.** With κ fixed at the tier-1 cheap law and the frozen 8064 chain, the count posterior given the labelled facts, ∝ κ(c)·P(labels ∣ c), has a median mean of 56 facts. That is 4.9 times the strict count (quartiles 3.1× and 7.0×), and 68 of 89 documents are above 3×. So on most partial documents the content gradient at the first updates comes from lists about five times too long. This is still far shorter than the 8064 chain's own law (about 250).

An aligned answer is not to bend that posterior: it is the exact posterior of P′, and bending it would break condition 3. Two parts of the design teach the content at the right length directly:
- known-count documents put END at their count and score the facts within it;
- the alignment draw of partial documents now comes from P′, so their labelled facts are placed within about 56 slots instead of about 250.

The risk is made visible from the first update. Per update the trainer logs the mean of E_P′[C ∣ labels] / L on partial documents and E_P′[C ∣ condition] / L on known-count documents. If the partial-document ratio does not fall while the content at the right length is relearned, that is a pathology to diagnose, not a reason to remove the count node.
