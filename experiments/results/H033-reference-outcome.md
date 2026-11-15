# H033 theory and local CPU outcome

**MEASURED — PASS:** The one registered run passed1 Bun test,0 failures, all14 required reference sections and exact fixture-count coverage, in3.10 seconds wall; numerical computation took3.075219767 seconds. This is a mathematical-reference outcome, not an extraction-quality SURVIVES/KILLED decision.

**READ FROM A SOURCE — provenance:** Initial registration `73e5e97`; complete prospective reference/revision `d29400f`; specification/contract history `8127616`; approved review and frozen registration `4ab81afad675fde085b9151a3e9a6461a8aab6b9`. The configured repository identity was used for commits; no model was implemented or run.

**MEASURED — commands executed once:**

```sh
bun experiments/tools/validate-entry.mjs experiments/ledger/H033-true-soft-diffusion.json
H033_ACTUAL_MAX_SUPPORT=638 bun test experiments/tools/true-soft-diffusion-reference.test.mjs
```

**MEASURED — registration validation:** `valid:true`, registration commit `4ab81afad675fde085b9151a3e9a6461a8aab6b9`. Ledger SHA256 `f3daf5c71e15cf558caa61c174d865879eab8085daeaedb84324024f4e15c9ac`. Result `H033-reference-checks.json` SHA256 `8cfdc663184288c5827a7184ad4a4604e75a5fcbbbf0e372285c91b56a20e712`. The artifact contains reference/test source hashes and the complete fixed manifest, seeded samples, numeric rows and all pass flags. The artifact was created exclusively; no second run or exposed-seed adjustment occurred.

| Registered requirement | Evidence and outcome |
|---|---|
| Forward | PROVEN / PASS — specification §4 derives the Markov marginal; §5 derives the bridge and composition. MEASURED —78 direct/Markov/conditional/composed moment cases; maximum mean2.4362 SE and covariance2.4772 SE, below registered6 SE. H, clean and singleton cases included. |
| Joint reverse | PROVEN / PASS — total probability and induction give distribution recovery with the exact clean posterior. MEASURED —796 independent pointwise Bayes density identities, maximum log error1.6342482922482304e−13; K10/K12 each reproduce both opposite-correlation joint laws with30000 draws per case. Independent field projection loses the distinction, exact TV.4 from each target. |
| Objective | PROVEN / PASS — complete clean NLL summed over levels upper-bounds expected negative ELBO; K-weighted uniform time and doubled half-branch estimator preserve the declared objective. MEASURED —22 objective rows verify KL≤U≤CE and the Gaussian TV-weighted CE upper bound. K12 CE−ELBO gap9.2664964324; K10 gap7.4141017745. U is not trained: true binary probability.6 has U optimum.716395341. |
| Partial and supplied | PROVEN / PASS — canonical completion plus entropy gives an observed-event bound for fixed matching subsetB⊆A. MEASURED —44 partial objective rows, two supplied conditional distributions, unknown/unconstrained/matching/alias entropy, EMPTY/inactive versus positive NONE, incompatible exact supplied fields and n1 fixtures pass. Event NLL.0010005003 versus K12 completion CE bound27.004239620; naive event CE fails to bound the example bridge KL1.887146461. |
| Soft state | PROVEN / PASS — finite-time log-simplex mapping is invertible on the centered support. MEASURED —280 finite seeded/stress cases for n1,2,3,35,638,2668,16000; maximum scaled roundtrip3.61888e−13 f64 and4.17881e−7 f32, f32 normalization error3.16983e−7. All stored legal log probabilities finite;386800 temporary f32 exponent underflows were reported, not floored or deleted. |
| Schedule | PROVEN / PASS — unique monotone MAP-accuracy inversion and equal maximum normalized accuracy jumps. MEASURED —14 schedules/168 rows, largest reported inversion residual7.43849e−15; n638 and n16000 grids are printed in the specification, full precision in JSON. |

**MEASURED — joint counts:** K12 positive `[13452,1462,1506,13580]`, negative `[1555,13397,13521,1527]`; K10 positive `[13455,1470,1465,13610]`, negative `[1536,13560,13436,1468]`. Each row has30000 draws. Positive and negative target probabilities are `[.45,.05,.05,.45]` and `[.05,.45,.45,.05]`; all four target marginals are.5.

**MEASURED — variational gap detail:** Constant predictor K12: exact generated clean NLL1.0498221245, negative ELBO3.3313690615, diagnostic U sum5.0897116435, selected training CE sum12.5978654940. K10:1.0498221245,3.0841194705,4.6356586719,10.4982212450. Summed128/256 quadrature differences2.37137e−14/1.95642e−14. Individual CE−KL, U−KL and scalar-weighted CE values remain in every artifact row; looseness is not hidden.

**READ FROM A SOURCE — critic outcome:** Independent different-model review initially required revisions, then approved only this local command after inspecting the repairs. `H033-critic-review.md` retains every technical issue, including improper U scoring, canonical entropy, fixed matching, supplied compatibility, finite numerical scope, support coverage and fixture-count admission. No reviewer ran numerical code.

**READ FROM A SOURCE — retained limits:** Sampling checks participate in PASS and can fail by chance; the reported six-SE normal-approximation union estimate1.104978e−6 is not exact finite-sample coverage. Quadrature order agreement is not a certified integration interval and could share bias. Finite f32 fixtures do not prove exact Gaussian sampling, universal tail safety or information preservation after neural projection. The real-arithmetic proofs and finite checks are distinct evidence.

**READ FROM A SOURCE — protocol:** `validate-entry.mjs` supports dedicated registrations. `runner.mjs` has no dedicated command dispatch, and `decide.mjs` consumes paired extraction-document reports, not these identities. They were not invoked with fabricated reports or remote service actions; the frozen ledger remains unchanged after execution and this separate outcome records PASS per requirement. No trained-model F1, runtime gain, production sampler correctness, deployment or posterior identification from arbitrary partial labels is inferred.

**GUESS — next cost:** Implementing pair-coordinate state/evidence, unrestricted conditional joint sampling, variational completion and migration is materially larger than a constant change; engineer-time, device-test minutes and adaptation length are not measured. The investigation records a prior slow-core release build around2.8h and current training around61.16s/update, but neither is a forecast for this new model. The next authorized step would implement the single specified design and register focused CPU/device correctness and synthetic dependency checks before any training comparison; production remains untouched.
