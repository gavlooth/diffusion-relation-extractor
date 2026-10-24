# Multilingual Diffusion Relation Extractor

> **Historical architecture record through A4.** The A2–A4 controller, objective, call-count and checkpoint descriptions below are superseded, not native runtime options. The current v6/K64 A5 contract is [`references/joint_circuit.md`](references/joint_circuit.md) and [`references/a5_mentions_first.md`](references/a5_mentions_first.md); it takes precedence over those historical sections. Unchanged source-grounding and extraction-task requirements remain applicable.

**Engineering architecture specification — v1.3, agent-locked (14 October 2026)**  
**Amendment:** v1.3 = v1.2 plus the **normative** correction [`SPEC_v1_3_correction.md`](SPEC_v1_3_correction.md): encoder stages **6 and 11** become hybrid **local-window + 16 global relay** sparse attention; no 16th stage is added. Where v1.2 text conflicted with the correction, this file carries the corrected text.  
**Recorded deviation EXP-004 (approved by the user, 18 October 2026; record in `PLAN.md` §3):** subject/object pointers no longer select entries of a proposed span bank. `pointer_candidates` changes from `existing_source_span_bank_only` to `any_source_byte_boundary`: each relation query points at a start and an end boundary anywhere in the source document (§6.2.1). The span proposer, its trainable scorer, the 64/96 candidate cap and the old masked-pointer mode are removed. The provided-entities mode is unchanged.  
**Amendment EXP-004-A1 (approved by the user, 19 October 2026; record in `PLAN.md` §3):** four learned output heads (`BoundaryPairScorer`, `FactOutputDecider`, `DuplicateFactDetector`, `SameEntityLinker`) replace the decoder's fixed span, output, de-duplication and no-grouping rules and train jointly with EXP-004 (§6.2.2).  
**Historical amendment EXP-004-A2 (19 October 2026; record in `PLAN.md` §3):** introduced the learned wrong-now remasking and settled-slot policy with an eight-round horizon. Its runtime behavior is superseded by A3 below.
**Amendment EXP-004-A3:** LED-style editable proposals and retained answers, with remasking trained on next-proposal correctness after the chosen action. Approved implementation direction: 20 October 2026. See `PLAN.md` §3 and [`references/refinement.md`](references/refinement.md).
**Current source amendment EXP-004-A4 (21 October 2026):** a joint annotation circuit (Codpula adaptation) over the relation and four span endpoints, used inside all eight A3 calls and at the terminal readout, trained with a coupling loss. Native source policy is `learned_output_heads_v4`. See `PLAN.md` §3 and [`references/joint_circuit.md`](references/joint_circuit.md).
**Scope:** the *small*, bidirectional relation-extraction (RE) model operating on **existing, immutable text**, including text emitted upstream by another model. This is **not** the 48-layer, Set/Block Diffusion general-purpose LLM.

> **Design status.** The component families are backed by publications, but their particular arrangement, small-model dimensions, bidirectional GDN-2 adaptation, oHC integration, the learned-relay hybrid attention at stages 6 and 11, and graph-guided relation diffusion are **proposed architecture choices**, not a validated published system. Defaults below are initial experiments, not benchmark-proven optima.

## 0. Executive decisions

The model takes **already-existing multilingual text**, extracts or receives entity mentions, and predicts typed, directed relationships with optional evidence spans. A fixed-cost bidirectional document encoder runs **once**; a small diffusion denoiser revises **masked annotations attached to positions in that same text**, not the original text or new text tokens. It must not include a text-generation decoder or vocabulary-output projection. **No text-generation decoder may be present anywhere in the RE graph.**

**Backbone: exactly 15 computational stages, not 30.**

```text
Multilingual UTF-8 text
        |
SentencePiece Unigram + UTF-8 byte fallback
        |             immutable source bytes + offset map
        |             optional supplied entity mentions (provided-entities mode)
factorized embedding 131072 -> 256 -> 512
        |
4-stream oHC document backbone (15 sublayers total):
    1  local window attention       6  local + 16 global relay      11 local + 16 global relay
    2  dynamic wavelet              7  dynamic wavelet             12 dynamic wavelet
    3  latent n-gram #1             8  latent n-gram #2            13 latent n-gram #3
    4  bidirectional GDN-2          9  bidirectional GDN-2         14 bidirectional GDN-2
    5  SwiGLU #1                   10  SwiGLU #2                   15 SwiGLU #3

  document streams  H ∈ [B,T,4,512]    read/written by all 15 stages
  relay sidecar     G ∈ [B,16,4,512]   16 learned relays, read/written ONLY at stages 6 and 11;
                                       passed through unchanged at every other stage;
                                       not source text, no offsets, never a pointer/evidence candidate

  stage 1:       source -> its ±128 window                                  (no relays)
  stages 6, 11:  source -> its ±128 window + all 16 relays   (one softmax)
                 relay  -> all valid source tokens + all 16 relays
        |
cache early document bank (after stage 5) and final bank (after stage 15); source positions only
        |
entity/mention pooling -> directed candidate annotation slots
        |  [MASK_SUBJECT_POINTER, MASK_RELATION, MASK_OBJECT_POINTER, MASK_EVIDENCE]
        |  fields point ONLY to spans/tokens of already-existing source text
        |
   iterative source-anchored annotation diffusion (4 steps initially; up to 8):
       (A) SPARSE GLOBAL ATTENTION #1: relation-query -> all early source tokens (stage-5 bank, not relays)
       (B) small graph interaction and nonlinear relation update
       (C) SPARSE GLOBAL ATTENTION #2: relation-query -> all final source tokens (stage-15 bank, not relays)
       (D) masked field logits -> soft annotation update -> energy/constraints
        |
 typed relation triples + calibrated scores + source byte offsets
 (optional displayed text is a substring copied from source, never generated)
```

There are **3** local-attention stages (**one local-only** at stage 1 and **two local/global hybrid** stages at 6 and 11), **3** wavelet stages, **3** Lngram modules, **3** bidirectional GDN-2 stages, and **3** SwiGLU stages; **3 Lngram modules is a hard architectural cap**. The two hybrid stages add **16 persistent learned global relay** positions that exchange document-wide context in two hops (stage 6 → stage 11); see §2.1 and §3.1.2. Relays are compressed communication, not exact source lookup. **Two mandatory SPARSE GLOBAL ATTENTION layers** operate on relation queries in the **small relation denoiser** at **every diffusion iteration**. They are *additional dedicated layers*, not a hidden replacement for local attention, not merged into Lngram, not replaced by the encoder relays, and not counted as document-encoder stages. See **§4.1** for their attention pattern, mathematics, tensor contract, and strict acceptance tests.

### Mandatory sparse retrieval layers — at a glance

**SPARSE ATTENTION IS INCLUDED.** There are **two dedicated asymmetric, Longformer/ETC-inspired global attention layers in the repeated relation denoiser**, named `SparseGlobalAttention1` and `SparseGlobalAttention2`. Each uses `M` relation-slot queries to attend to **all `T` source-token keys/values** (so the attention matrix is `M × T`, never `T × T`), from respectively stage-5 and stage-15 source banks. They execute on every soft diffusion iteration. This is the **required sparse mechanism**, not an optional future extension. Their exact implementation contract is **§4.1**; the loop that invokes them is **§6.4**. Their placement **does not expand the 15-stage backbone**.

### Baseline dimensions

| Symbol | Meaning | Initial value |
|---|---|---:|
| `B` | documents per minibatch | variable |
| `T` | tokenized length, excluding padding | typical 512–2048; max 4096 |
| `V` | shared tokenizer vocabulary size (includes specials/bytes) | 131,072 |
| `d_emb` | token lookup embedding | 256 |
| `d` | width of each computational mixer/readout | 512 |
| `S` | persistent oHC residual streams | 4 |
| `L` | total backbone computational sublayers | 15 |
| `L_N` | number of Lngram modules | **3** |
| `L_F` | number of SwiGLU modules | **3** |
| `d_ff` | each SwiGLU intermediate width | 1024 |
| `h_local`, `d_head` | local attention heads × head dimension | 8 × 64 |
| `w` | *radius* of bidirectional local attention | 128 each side (at most 257 positions) |
| `G_relay` | learned global relay slots at hybrid stages 6 and 11 | **16**, persistent from start to end of the encoder |
| — | global relay stream bank | `[B,16,4,512]` |
| `global_relay_heads`, `global_relay_head_dim` | hybrid-stage attention heads × head dimension (source and relay queries) | 8 × 64 |
| `J` | wavelet decomposition levels | 4 (5 bands) |
| `g_wave` | wavelet gate groups | 8, each spanning 64 channels |
| `h_delta_dir` | GDN-2 heads in **each direction** | 4 |
| `d_k_delta`, `d_v_delta` | key/value widths per recurrent head | 32, 64 |
| `M` | relation query slots | provided entities: all ordered candidate pairs, chunked if many; source-boundary mode (EXP-004): `M(T) = max(64, ceil(10·T/29))` per document (64 at `T ≤ 185`, 177 at `T=512`, 707 at `T=2048`, 1413 at `T=4096`), measured on training data (§6.2.1) |
| `R` | relation labels including `NO_RELATION` | example 64; ontology-dependent |
| `h_global`, `d_global_head` | relation-to-document attention | 8 × 64 |
| `K_diff` | relation denoising iterations | 4 initially; compare 6, 8 |
| `d_graph` | relation-slot/graph hidden width | 512 |
| `dtype` | training activations | BF16; FP32 for sensitive accumulations |

All figures are configurable. The model is intended to be *small relative to a general LLM*. Its parameter budget is heavily affected by the multilingual tokenizer and Lngram tables; see §12.


### 0.1 Non-generative, source-anchored masking: normative task definition

**User requirement — MUST implement:** the relation extractor receives text that has **already been written or emitted**. It must **mask annotations on that existing text**, not generate, rewrite, or reconstruct the text. The immutable source bytes and original input token IDs are read-only throughout RE inference.

Example (byte offsets in this ASCII illustration):

```text
EXISTING SOURCE:  Alice founded Acme.
                 [0:5] [6:13] [14:18]
ANNOTATION MASK:  (subject_span=?, predicate=?, object_span=?, evidence_span=?)
PREDICTED:        (subject=[0,5), predicate=FOUNDED, object=[14,18), evidence=[6,13))
OUTPUT:           annotations and pointers only; source stays "Alice founded Acme."
```

The question marks are **fields over this source**, not `[MASK]` replacements for text tokens. Role/predicate/evidence markers may be rendered as an overlay in a UI, but they are **not inserted into the source or into the SentencePiece vocabulary**. Extraction does not sample new word tokens or run a language-model head.

Two source-anchored operating modes are required:

1. **Provided entities (baseline).** Source span endpoints are supplied with the input. Create ordered `(subject_entity_id, object_entity_id)` candidates, mask the **predicate** and optionally **evidence** annotations. Subject/object pointer fields are visible constants, never re-generated. The denoiser revises relation-label distributions over these candidate links.
2. **Masked source-boundary pointers (EXP-004, same immutable source).** Without supplied entities, each of `M` relation queries additionally masks subject start, subject end, object start and object end. Each boundary is predicted over every source token of the document plus `NONE`, then refined to a raw UTF-8 byte boundary inside the chosen token piece (§6.2.1). Recovered subject/object text, if requested, is obtained by slicing the immutable source at the selected byte offsets. Do not introduce a sequence decoder.

A third mode (free-form verbalization, writing relation triples as prose, rewriting masked source words, or generating unseen entity names) is **explicitly out of scope**. `NO_RELATION` or `EMPTY_SLOT` denotes a missing relation; never hallucinate a text surface to fill it.

### 0.2 Frozen architecture decisions and source precedence for coding agents

This file is the **normative target architecture**, including RE-specific adaptations. Papers specify *how a named component works*, **not** which components or how many to place in our model. Use this precedence whenever there is a conflict:

1. **The user's locked requirements and the dimensions/schedules in this file.** Do not change them for paper fidelity.
2. **Published mathematical definitions and authors' released implementations** for the *internal algorithms* selected below.
3. **Explicitly labeled task adaptations** in this file (bidirectional scans, smaller Lngram, annotation masking, reduced SwiGLU schedule, learned global relays at stages 6 and 11).
4. Only then engineering optimizations that pass reference-equivalence tests and do not alter results.

No agent may silently swap modules, add attention heads/layers/FFNs, change the denoising target, change the tokenizer algorithm, or replace exact retrieval with approximate top-k routing. If a published reference is unavailable, internally inconsistent, or requires a different design, **stop that component, document the discrepancy, and preserve the architecture** rather than inventing a substitute. Research improvements require a separately named experiment and an explicit architecture revision.

**Source-to-implementation contract:**

| Component / reference | MUST reproduce or preserve | Our explicitly proposed adaptation | MUST NOT substitute | Acceptance evidence |
|---|---|---|---|---|
| Tokenizer **[1,2,15,16]** | SentencePiece **Unigram**, UTF-8 byte fallback, stable offsets | separate NFC/raw-byte alignment, factorized `131072×256→512` | English-specific tokenization, ordinary BPE without byte fallback, generated text | round-trip and raw span tests, measured per-language fragmentation |
| Source-anchored RE **[14]** | source-span / token-pointer semantics | diffusion over masked source annotations, not prose; EXP-004: factorized start-then-end boundary pointers over every source token plus an in-piece byte boundary | seq2seq triple generation or masked-language reconstruction; `T×T` span matrices | every predicted surface is a valid substring of original input |
| oHC **[3,20]** | 4 streams, quaternion-pair `SO(4)` residual mixer | our 15-operator oHC read/write wrapper; a persistent 4-stream relay sidecar `G ∈ [B,16,4,512]` read/written only at stages 6 and 11 (§2.1) | Sinkhorn mHC, ordinary residual, xHC in default, single-stream residuals for the relays | `QᵀQ≈I`, `det(Q)≈1`; gradient and stream-diversity tests, on both source and relay write-backs |
| Local attention, stage 1 **[22]** | exact local QK/V pair interaction; **local-only**, no relays | window radius 128 on both sides | no-op convolution or approximate cosine scores | synthetic local-copy test, exact mask coverage, no relay keys at stage 1 |
| Hybrid local + global-relay attention, stages 6 and 11 **[22,23,24]** | Longformer/ETC global-local principle: each source query sees its ±128 window **and** all 16 relays in **one** softmax; each relay query sees all valid source tokens and all relays | **16 added learned relays** (not designated source tokens), separate source and relay Q/K/V/O per stage, relay state persists from stage 6 to stage 11 through oHC (§3.1.2) | random keys (BigBird random blocks), learned or per-query top-k key selection, k-means/hash routing, source-index-designated globals, two independent softmaxes added together, `T×T` encoder attention. **No exact source lookup is delegated to relay tokens**: exact per-position retrieval stays in `SparseGlobalAttention1/2` (§4.1) | dense masked reference on short sequences (forward + backward, with padding), mask-geometry test, two-hop test, relay-gradient test (§3.1.3) |
| WNet-Dyn **[5,17]** | **undecimated** wavelet bands; per-token/per-group **sigmoid** gates; value modulation | 8 groups, 4 levels, 3 standalone wavelet stages | softmax gates, Haar downsampled isolated blocks, FFT only | compare paper Eqs. (6–7), reconstruct bands, receptive-field test |
| Lngram **[6,7,18]** | discrete latent symbols, exact suffix-address lookup, context-aware readout, counterfactual surrogate | 3 injection stages; 256-bit compact code; n={2,3} | tokenizer n-gram hash table, naive STE-only learning, >3 injections | exact index tests, nonzero discretizer gradients, table utilization |
| GDN-2 **[8,19]** | key-channel decay, **separate key-side erase and value-side write**, delta-rule update | independent forward and reverse recurrences, 3 stages | scalar-gated GDN, generic GRU/Mamba, forward-only scan | check Eqs. (8–12), scalar reference vs optimized scan |
| SwiGLU | 3 standalone `512→1024→512` feature mixers | deliberately **3**, not per-block FFN | 15 hidden SwiGLUs/30-sub-layer design | assert 15 total backbone stages and exactly 3 FFNs |
| Two **SPARSE GLOBAL ATTENTION** layers **[22,23,24]** | exact relation-query-to-all-source cross-attention; only `M` query rows, no `T×T` document self-attention | two *separate* layers in each denoiser step; early bank at stage 5 and final bank at stage 15 | replacing with an ordinary Longformer symmetric token-level block, top-k key sampling, pooled tokens, one combined read | compare against dense cross-attention reference, no `T×T` scores, both remote-evidence needle tests |
| Soft diffusion **[9,10]** | mask/soft-prediction feedback and revisable uncertain states | probability simplexes over masked *annotation fields* | token-generation diffusion, mandatory hard argmax per step | fixed source hashes, no `V`-sized output logits, noisy-label tests |
| Guidance **[11,12]** | distinguish soft energy bias from hard factor constraints | learned relation-graph energy, exact small-component factors | stating that energy guarantees validity; hard rules from uncertain predictions | solver validity tests and no guidance-induced recall collapse |

**Published vs proposed:** WNet-Dyn, Lngram, GDN-2 and oHC are published components. Their *arrangement*, our **three-FFN schedule**, **bidirectional GDN-2**, the **learned-relay, two-stage, oHC-wrapped hybrid attention** at stages 6 and 11, **source-anchored soft relation/pointer diffusion**, and our two-pass early/final retrieval are experimental adaptations. Do not label the integrated system as a published, replicated architecture.

---

## 1. Multilingual language coverage and tokenizer

### 1.1 What “supports all languages” actually requires

The tokenizer **must accept any valid UTF-8 text without an unknown-character failure**. That is an engineering guarantee, unlike equal extraction accuracy across every language (which **cannot** be guaranteed without representative pretraining, supervised examples, evaluation, and adequate context length).

Use **one universal tokenizer**, not English- or whitespace-specific segmentation. Choose **SentencePiece Unigram** with `byte_fallback=true`. Any uncommon Unicode scalar can be represented as its UTF-8 byte sequence when a learned subword is unavailable. SentencePiece documents this behavior [1,2].

Suggested tokenizer policy:

```yaml
tokenizer:
  family: sentencepiece
  algorithm: unigram
  vocab_size: 131072             # inclusive of specials + fallback bytes
  byte_fallback: true
  character_coverage: 0.9995     # byte fallback covers the remainder
  externally_normalize_to: NFC  # preserve case, diacritics and language distinctions
  sentencepiece_normalizer: identity
  sentencepiece_remove_extra_whitespaces: false  # do not collapse source whitespace
  sentencepiece_add_dummy_prefix: false          # keep simple byte/offset mapping
  preserve_case: true
  strip_accents: false
  transliterate: false
  special_tokens: ["<unk>", "<bos>", "<eos>", "<pad>", "<doc>"]
  entity_spans_inserted_as_tokens: false
  relation_mask_embedding: separate_from_text_tokenizer
```

**Normalization rule:** NFC is a policy choice, not a universally safe semantic equivalence. Preserve original input bytes. Supply a reversible *alignment map* from raw UTF-8 offsets to normalized character and token offsets. Do **not** apply blanket NFKC, case-folding, accent removal, translation, or script romanization to the original source text. These can change entity spellings or destroy exact offsets.

Use half-open byte offsets `[start_byte, end_byte)` for annotation/output. Also expose Unicode code-point/grapheme offsets to applications if useful. For Arabic/Hebrew bidirectional display, keep offset semantics in **logical source order**, never visual screen order.

**Agent constraint [1,2,15,16]:** use the actual SentencePiece training flags `--model_type=unigram --byte_fallback=true --normalization_rule_name=identity --remove_extra_whitespaces=false --add_dummy_prefix=false`; verify the runtime supports them. Never silently substitute BPE, GPT-2 byte-BPE, or a whitespace word tokenizer. Treat exact source-byte recovery as an offset-map operation; do not rely on the tokenizer alone to recreate altered/normalized raw text.

**Tokenizer training corpus:** draw from numerous language families and writing systems; stratify sampling by script/language; avoid letting English, Chinese, and other high-resource languages consume nearly all merge/subword capacity. Suggested regression languages include English, Greek, Basque, Arabic, Hebrew, Farsi, Urdu, Hindi, Bengali, Tamil, Thai, Lao, Khmer, Chinese, Japanese, Korean, Vietnamese, Turkish, Finnish, Hungarian, Swahili, Amharic, Armenian, Georgian, and mixed-language documents. This is a *test suite*, not a statement that these are the only supported languages.

Track per language/script:

- bytes per token, Unicode characters per token, and length inflation relative to major languages;
- share of byte-fallback pieces and truncation rate;
- entity span/offset round-trip accuracy;
- F1 by language, script, entity type, and relation type;
- code-switching, emoji, uncommon characters, combining marks, zero-width joiners, and right-to-left text.

Acceptance tests: `decode(encode(NFC(text))) == NFC(text)` for valid representative UTF-8, **zero unintended `<unk>` pieces**, exact raw-span reconstruction, no language-specific segmentation prerequisite. If SentencePiece's whitespace serialization needs special handling, test it explicitly instead of assuming perfect byte-level reversal.

### 1.2 Embedding dimensions and parameter saving

The large tokenizer must not force a 131K × 512 input table.

```text
ids                         [B,T]
embedding E: [131072,256]   [B,T,256]
projection P: [256,512]     [B,T,512]
position information        [B,T,512] (relative or rotary in attention; no absolute table required)
4-stream init               [B,T,4,512]
```

Token table parameter count: `131072*256 = 33,554,432` weights; the extra `256*512 = 131,072` projection is small. **No vocabulary-sized output head** is needed because the target is a small *relation label* vocabulary, not free-form text generation.

For oHC initialization, use four trainable stream offsets/scales plus the projected token features; initially make the four streams near-identical but slightly perturbed rather than four unrelated random embeddings. Use padding masks in *all* text operators.

### 1.3 Entity spans: supplied or predicted

Two explicit operation modes:

1. **Gold/provided-entities mode (recommended first):** input gives entity IDs, types if known, and one or more mention spans in raw-text byte offsets. Measure pure relation-extraction quality without confounding entity detection.
2. **End-to-end mode (EXP-004):** no span proposal stage. The relation queries of §6.2.1 point directly at subject/object start and end boundaries over the whole document, so mention detection and relation extraction are one diffusion problem. There is no span length cap and no candidate cap.

Handle multiple mentions by pooling each mention's start/end and interior tokens, then attention-pooling the mentions into an entity representation. Do not assume every entity consists of one contiguous short phrase.

---

## 2. Backbone tensor contract and layer accounting

The core state is `X_l ∈ R[B,T,4,512]`, plus the persistent relay sidecar `G_l ∈ R[B,16,4,512]` (§2.1) that only stages 6 and 11 read and write. **Each row in the next table is exactly one sublayer**, with one hyperconnection read, one operation, and one write-back. A standalone SwiGLU counts as one of those rows; there is *no hidden additional FFN* after every row.

| Stage | Schedule name | Operator | Input/output through oHC read and write | Special role |
|---:|---|---|---|---|
| 1 | `local` | Local bidirectional attention (local-only, no relays) | `[B,T,512] -> [B,T,512]` | exact near-token matching |
| 2 | `wavelet` | Dynamic undecimated wavelet | same | multiscale transport |
| 3 | `lngram` | Lngram #1 | same | latent local-pattern lookup |
| 4 | `gdn2_bidir` | Bidirectional GDN-2 | same | compressed contextual associations |
| 5 | `swiglu` | SwiGLU #1 | same | nonlinear channel transformation; save **early** bank |
| 6 | `local_global_relay_sparse` | Hybrid local + global-relay sparse attention #1 | source `[B,T,512] -> [B,T,512]` and relays `[B,16,512] -> [B,16,512]` | precision after propagation; relays gather document-wide context (hop 1) |
| 7 | `wavelet` | Dynamic undecimated wavelet | same as stage 2; relays pass through | another scale mix |
| 8 | `lngram` | Lngram #2 | same; relays pass through | retrieve patterns from deeper features |
| 9 | `gdn2_bidir` | Bidirectional GDN-2 | same; relays pass through | recurrent context integration |
| 10 | `swiglu` | SwiGLU #2 | same; relays pass through | nonlinear channel transformation |
| 11 | `local_global_relay_sparse` | Hybrid local + global-relay sparse attention #2 | source and relays, as stage 6 | final nearby dependency matching; relays return document-wide context (hop 2) |
| 12 | `wavelet` | Dynamic undecimated wavelet | same | wide structured context |
| 13 | `lngram` | Lngram #3 | same | last latent-pattern lookup |
| 14 | `gdn2_bidir` | Bidirectional GDN-2 | same | final bidirectional recurrence |
| 15 | `swiglu` | SwiGLU #3 | same | final channel transform; save **final** bank |

Backbone depth is therefore **12 sequence/memory mixers + 3 FFNs = 15 computational stages**, exactly as in v1.2: only the operator kind of stages 6 and 11 changes (`local` → `local_global_relay_sparse`), no stage is added, and the three SwiGLUs stay at stages 5, 10 and 15. **Separately, each diffusion iteration contains two dedicated sparse global-attention layers** (`S1` and `S2`) with an intervening graph-mixing operation. Those operations are not folded into any of the 15 document stages and are counted separately in runtime analysis (§4.1, §6.4).

### 2.1 oHC wrapper (default) — sources [3,20]

For one document position, write its residual streams as `X_t ∈ R[4,512]`. The layer first obtains one 512-dimensional work vector:

\[
u_t = \sum_{s=1}^{4} a_{t,s}\,\operatorname{RMSNorm}(X_{t,s}),\qquad a_t\in\mathbb R^4.
\]

Apply the stage's function `F_l` independently of the hyperconnection control:

\[
f_t=F_l(u)_t\in\mathbb R^{512}.
\]

Then mix the four residual streams and write the computed result:

\[
X_{l+1,t}=Q_{l,t}X_{l,t}+\gamma_l\,b_{l,t}f_t^\top,
\quad Q_{l,t}\in SO(4),\ b_{l,t}\in\mathbb R^4.
\]

`b fᵀ` is an outer-product write to the stream axis. The orthogonal matrix may be input-dependent; parameterize it using unit-quaternion pairs as in oHC [3]. Initialize `Q` near identity, initialize residual-write scales `γ_l` conservatively, and normalize/read streams stably.

**Hard agent test [3,20]:** construct quaternion-pair `Q` and verify `QᵀQ≈I`, `det(Q)≈1` at initialization and for random gates; do not use Sinkhorn or a row-normalized matrix as an "equivalent" replacement.

**Guarantee boundary:** `||QX||_F = ||X||_F` for the orthogonal mixing term **alone**; adding `γ b fᵀ` does not preserve norm. Check residual growth empirically. This expression is a clean *implementation contract*, not a statement that it duplicates the authors' exact kernels.

**Alternative research branch:** xHC-like `N=8`, `k=4` active *write* streams, with a dense read from all eight and four selected writes. The paper validates 16 persistent/4 active streams at much larger model scale [4]. Combining xHC active writes with oHC orthogonal mixing of the four selected streams is **our untested hybrid**. Do not enable it in the baseline or treat it as equivalent to published xHC.

#### 2.1.1 Persistent global relay sidecar (stages 6 and 11) — correction §2.2

- `H ∈ R[B,T,4,512]` is the normal document residual-stream bank.
- `G ∈ R[B,16,4,512]` is the persistent sidecar relay residual-stream bank. Initialize it from **16 learned relay vectors** with trainable stream initialization (`learned_per_slot_four_stream`), broadcast to each document in the minibatch. It is **not** a tokenizer entry, source text, or a hidden appended character.
- At stages **6 and 11**, oHC reads both `H` and `G` into the work vectors `U_H ∈ R[B,T,512]` and `U_G ∈ R[B,16,512]` and writes the source and relay outputs back through their residual-stream updates (the equations above, applied per document position and per relay position), preserving the four-stream `SO(4)` mixing contract. Record in the oHC reference note whether relay positions use the stage's source controller parameters or their own; either way the `SO(4)` and gradient tests cover both write-backs.
- At every other stage, pass `G` through **unchanged**. In particular, do **not** run wavelet filters, Lngram lookups, source position encodings, or GDN-2 recurrent scans over the global relays. They are not members of the one-dimensional source sequence.
- Stage 1 remains **pure local attention**; global relays are not used or updated there.
- Relay positions may have learned type embeddings or biases distinct from source positions. They do not receive source text offset IDs.
- Relays are never read out into `H_early` or `H_final`, and never become source-span, entity, evidence, or pointer candidates (§4). They influence `H_final` only through the source states they write into at stages 6 and 11.
- For the xHC research branch only, relay state must use the same documented stream-count/write-selection contract as source state; do not silently revert relays to single-stream residuals.

---

## 3. Mixer implementations

### 3.1 Local attention (`L`, stage 1) and hybrid local + global-relay attention (`H`, stages 6 and 11) — sources [22,23,24]

All three attention stages share the local part: radius **128 on each side** (up to 257 source positions per query), eight heads of width 64, padding masked, no cross-document attention. Stage 1 is **local-only**. Stages 6 and 11 add **16 learned global relays** (§2.1.1) with two-way source↔relay edges in the same attention operation. No encoder stage attends from a source token to a source token outside its window directly; non-local source exchange goes through the relays across stages 6 → 11.

#### 3.1.1 Stage 1: pure sliding-window attention

- Input `U: [B,T,512]`.
- `Q,K,V`: `[B,8,T,64]`, `W_O: [512,512]`.
- Bidirectional sliding neighborhood centered on token `t`: `max(0,t-128)` through `min(T-1,t+128)`.
- No full-document attention inside the encoder; use fused local/sliding-window kernels when available.
- Use RoPE or a learned relative position bias consistently; no need for language-specific positions.
- Mask padding; document/chunk boundary conditions are explicit.
- The operator can select exact positions **inside its window** but not arbitrarily far outside it. Stage 1 neither reads nor updates the relays.

\[
L_t=\operatorname{softmax}\!\left(\frac{Q_tK_{\mathcal W(t)}^\top}{\sqrt{64}}+B_{\mathrm{relative}}\right)V_{\mathcal W(t)}W_O.
\]

Self-attention interaction cost approximately `O(B*T*(2w+1)*d)` excluding projections.

#### 3.1.2 Stages 6 and 11: hybrid local + global-relay sparse attention — correction §2

Use the **ETC / Longformer global-local principle** [22–24] with **16 added learned relay tokens**, rather than designating 16 source tokens as global. Their purpose is to exchange document-wide context. Added relays have **no source offsets** and can **never** be selected as entity spans, evidence, or relation-output pointers.

For source position `i`, its local support is

\[
\mathcal W(i)=\{j: \max(0,i-128)\le j\le \min(T-1,i+128)\}
\]

(restricted to valid positions of the same document). With the 16 relay positions `\mathcal G={g_1,…,g_16}` the attention supports are

\[
\operatorname{AllowedKeys}(\text{source}_i)=\mathcal W(i)\cup\mathcal G,
\qquad
\operatorname{AllowedKeys}(\text{relay}_a)=\{\text{all valid source positions of the document}\}\cup\mathcal G.
\]

Every ordinary source token sees its sliding window **and** all 16 relays; every relay sees all valid source tokens of its document and all relays (including itself). Non-local source-to-source edges are **not** created directly.

**Forward calculation.** Let `U_H ∈ R[B,T,512]` and `U_G ∈ R[B,16,512]` be the oHC readouts of the source and relay stream banks. Each hybrid stage has **independent learned projections for source and relay tokens** (compare the separate local/global projections of [24]):

\[
(Q_H,K_H,V_H)=\operatorname{Project}_H(U_H),
\qquad
(Q_G,K_G,V_G)=\operatorname{Project}_G(U_G),
\]

with `Q_H,K_H,V_H: [B,8,T,64]` and `Q_G,K_G,V_G: [B,8,16,64]`; output projections `W_O^H, W_O^G: [512,512]`. Stages 6 and 11 are parameterized independently of each other and of stage 1.

For source query `i`, **one softmax over its local source keys and the relay keys**:

\[
Y_{H,i}=W_O^H\left(
  \operatorname{softmax}_{j\in\mathcal W(i)\cup\mathcal G}
  \left(\frac{q_{H,i}^\top k_j}{\sqrt{64}}+b_{ij}\right)
  \cdot v_j
\right).
\]

For relay query `a`, **one softmax over the full source + relay bank**:

\[
Y_{G,a}=W_O^G\left(
  \operatorname{softmax}_{j\in\mathcal D\cup\mathcal G}
  \left(\frac{q_{G,a}^\top k_j}{\sqrt{64}}+b_{aj}\right)
  \cdot v_j
\right),
\quad \mathcal D=\{\text{valid source positions } 1,\dots,T\}.
\]

Here `k_j, v_j` come from `K_H, V_H` for source positions and from `K_G, V_G` for relay positions. Each `Y` is the output of **one sequence-mixer operation** in the oHC read/write wrapper (§2.1): `Y_H` is written to `H`, `Y_G` to `G`. **Do not add an FFN to stages 6 or 11.** Relay residual streams persist from stage 6 to stage 11.

**Synchronous semantics.** Source and relay outputs of a stage are both computed from the **same pre-stage** source and relay values. Do **not** first update relays and then let source tokens attend to the freshly updated relays in the same stage; that would add an attention pass. A distant token can enter a relay at stage 6 and influence another source position at stage 11: an explicit two-hop route.

**Padding and numerical requirements.**

- Source padding masks apply to all source-key portions of both attention patterns. Relay slots are always valid.
- **No cross-document attention** when batching or packing examples: each document has its own relay state, and a relay attends only to its own document's source positions.
- Local-source and relay logits share **one normalization per query**. Independent softmaxes followed by addition change the mechanism and are **not** the baseline.
- Keep `radius_each_side=128` (**up to 257 local source positions**), not "window width 128" or radius 64; those would be separate experiments.
- Include self/source positions and relay–relay positions as specified. The relative-position term `b` (or RoPE) is defined for source–source pairs; relays have no source position. Document the convention used for source–relay and relay–relay pairs (e.g. no rotary phase on relay queries/keys, optional learned relay bias) in the attention reference note.
- Build windowed/block-sparse score computations; **never allocate** `[B,heads,T,T]` in the encoder in production. A dense masked reference is acceptable only for short correctness tests.

**Cost.** For document length `T`, radius `r=128` and `G=16` relays, the upper bound on attention-score entries **per head** for one hybrid stage is

\[
T(2r+1+G)+G(T+G)=T(2r+1)+2TG+G^2.
\]

At `T=2048` this is `592,128` logical comparisons per head (ignoring the smaller neighborhoods at sequence ends), against `526,336` for the pure window. The additional **65,792** per head is about **12.5% more than the local score-count bound** — a score count, **not a latency figure**; across stages 6 and 11 the extra upper bound is twice that. Projections, kernel efficiency and memory traffic are measured separately. With fixed `r` and `G` the cost is `O(T(r+G)+G²)` per hybrid stage, linear in `T`. Relay paths are compressed communication, **not exact arbitrary distant source-to-source retrieval**.

#### 3.1.3 Mandatory tests for the attention stages — correction §6

Build a dense *masked-reference implementation for short sequences* and compare the production sparse implementation against it (forward and backward, with padding) before performance optimization.

1. **Stage count:** exactly 15 backbone operations; stage IDs and kinds match §2; three Lngrams and three SwiGLUs.
2. **Mask geometry:** at stages 6 and 11, `source_i` sees exactly its ±128 source window and all 16 relays; `relay_a` sees all nonpadding source positions and all relays. Stage 1 sees no relays.
3. **Single-softmax equivalence:** source attention with local + relay logits matches the dense masked reference with a **single** softmax per query; no averaging of two branches.
4. **Projection contract:** source Q/K/V/O and relay Q/K/V/O are separately learned within each hybrid stage; stages 6 and 11 are independently parameterized.
5. **Two-hop communication:** with the intermediate non-attention stages set to identity, a source change at `j` far outside `i`'s window at stage 6 affects the relay state after stage 6 and can affect `i` at stage 11. No same-stage long-distance source-to-source path exists.
6. **Relay persistence:** gradients from stage 11 to the stage-6 relay state and to the relay learned initialization are nonzero on a constructed task; stages 7–10 pass the relay bank through unchanged.
7. **oHC:** source and relay write-backs both follow the oHC contract; `SO(4)` mixing orthogonality (mixing term only) and finite gradients.
8. **No dense allocation:** profile production attention; no `[B,8,T,T]` tensor and no per-query full-document `TopK(T)` scan in the encoder.
9. **Source validity:** padding cannot influence outputs; tokens of another document cannot influence this document's source or relay states. Relays have no source offset or candidate span identifier.

Denoiser preservation, the non-generative invariant and the budget/ablation items of correction §6 are in §4.1.3, §6.6 and §10.

### 3.2 Dynamic wavelet (`W`) — stages 2, 7, 12 — sources [5,17]

**Required reading [5,17]:** WNet §4.1–4.2, especially Eqs. (6–7) and the à trous decomposition. Follow the paper's **independent sigmoid gates** and gated value product; softmax scale competition is not the baseline.

Use **undecimated** wavelet bands so every band has shape `[B,T,512]`, unlike a downsampled transform that could complicate entity-offset alignment [5].

- Input `U: [B,T,512]`.
- Projection `V=U W_i`, shape `[B,T,512]`.
- `J=4` levels => `[A4,D4,D3,D2,D1]`, five full-length bands.
- Start with db10-style longer filters (20 taps); compare shorter 12-tap alternatives in ablation. Use reflection/symmetric boundaries and test exact length preservation.
- Gates: `G = sigmoid(U W_g + b)`, shape `[B,T,5,8]`, broadcast each group across 64 feature channels.
- Result: `C_t = Σ_{j=0}^4 G[t,j,:] ⊙ B_j(V)_t`.
- Output: `W_t = ((C_t) ⊙ (U W_v)_t) W_o`.

\[
\operatorname{WaveMix}(U)=\left[\sum_{j=0}^{4}\sigma(UW_g+b)_j\odot B_j(UW_i)\right]\odot(UW_v)\;W_o.
\]

**Do not misdescribe the published WNet-Dyn as softmax gating.** It uses independent **sigmoid** gates, followed by multiplicative value modulation [5]. Softmax-over-scales is a possible competing *ablation*, not the reference formulation. Gates change the *mixture of already-computed scales*; they do **not** identify individual distant tokens.

For a 20-tap filter over four dyadic dilation levels, a coarse branch can have support of up to about `1 + (20-1)*(2^4-1) = 286` input positions before accounting for boundary treatment and layer composition. This is a support-length estimate, **not** an assurance that a distant token can be individually recovered, nor a hard semantic “radius.”

WNet's results are from small bidirectional language encoders; effectiveness as an RE component requires ablation [5].

### 3.3 Latent n-grams (`N`) — stages 3, 8, 13 — sources [6,7,18]

Use exactly **three independent Lngram modules**. Crucially, “three Lngrams” refers to the number of *injection stages*, not to the highest n-gram order. Each module can look up both latent 2-grams and 3-grams.

Lngram [6] constructs discrete keys from **hidden states**, *not raw tokenizer IDs*. This is attractive for multilingual pattern retrieval: different subword boundaries can still map onto useful learned latent symbols. It does **not** guarantee cross-language semantic equivalence.

#### Compact implementation proposal (not the paper's full-width default)

- Input `U: [B,T,512]`.
- Discretizer `W_q: [512,256]`, output `[B,T,256]`.
- Split 256 discretizer bits into `R_route=64` groups of `m_bit=4` bits each.
- A 4-bit code per route has `K_symbol=2^4=16` possible values.
- Create a separate **collision-free address within the discrete code space** for suffix n-gram orders `n ∈ {2,3}`.
- One table per order **per Lngram module** (not the training-complex multi-table option):
  - 2-gram table `E2: [64*16^2, 8] = [16,384,8]`;
  - 3-gram table `E3: [64*16^3, 8] = [262,144,8]`.
- Per order, gather 64 route vectors of width 8 and concatenate into `[B,T,512]`.
- Shared per-module key/value projections `[512,512]`; context-aware readout gates and final projection to `[B,T,512]`.
- Optional depthwise 3-tap bidirectional smoothing of the readout (appropriate to an encoder with the entire source known); this is an adaptation of the paper's causal short-convolution step.
- Train the hard discretizer with a specified straight-through/surrogate gradient and compare with the authors' counterfactual surrogate implementation [6,7].

For a route `r` at token `t`, let code bits be `b_{t,r,j}=1[(U_tW_q)_{r,j}>0]` and symbol

\[
a_{t,r}=\sum_{j=0}^3 2^j b_{t,r,j}\in\{0,\ldots,15\}.
\]

The exact address of an n-gram suffix is

\[
g^{(n)}_{t,r}=r\,16^n+\sum_{i=0}^{n-1}a_{t-n+1+i,r}\,16^i.
\]

The table therefore has `64*16^n` addressable keys for that order. Different *actual contexts* can still map to the same discretized key: this is **representation collision**, even without a hash collision. Track route entropy, key utilization, lookup hit diversity, and whether languages/scripts collapse into a few symbols.

**Memory arithmetic:** table entries/module = `16,384 + 262,144 = 278,528`; ×8 values = **2,228,224 parameters/module**, or **6,684,672** table weights across three modules. With projections/readout, real Lngram parameter cost is higher. At BF16, table weights alone occupy about **12.75 MiB** for all three modules; optimizer states and training gradients increase this substantially.

**Mandatory gradient rule [6,7,18]:** the paper reports that a naive straight-through estimator can fail to learn the discrete addressing path. Use the authors' counterfactual approximate surrogate gradient or implement its documented analytic counterpart and verify it against a small toy example. Do not present an ordinary STE as the published technique.

The paper recommends beginning with *single-table* and approximate gradients; complex multi-table training is not the first implementation target [6,7]. Test whether 2-grams alone capture much of the RE benefit before committing to 3-gram table cost. Treat `n=4` as a later memory-budget experiment, not an automatic escalation.

### 3.4 Bidirectional channel-wise Gated DeltaNet-2 (`D`) — stages 4, 9, 14 — sources [8,19]

This is **key- and value-channel-gated associative memory**, not one scalar independent recurrent memory per hidden feature.

For each direction:

- 4 recurrent heads.
- Each head `q,k ∈ R^32`, `v ∈ R^64`.
- Per-head state `S_t ∈ R[32,64]`.
- Forward output width `4*64=256`; reverse output width `256`.
- Concatenate forward/reverse -> `[B,T,512]`; optional `[512,512]` output projection.
- Per head/step channel-wise decay `α_t∈(0,1]^32`, erase gate `b_t∈[0,1]^32`, write gate `w_t∈[0,1]^64`.

For each head and direction, **replicate GDN-2 §3.1, Eqs. (8)–(12) [8,19]**. The compact recurrence below specifies required state semantics; the forward/reverse combination is our RE adaptation:

\[
\begin{aligned}
D_t &= \operatorname{Diag}(\alpha_t), &\bar S_t &= D_t S_{t-1},\\
e_t &= b_t\odot k_t, & z_t &= w_t\odot v_t,\\
r_t &= \bar S_t^\top e_t, & S_t &= \bar S_t+k_t(z_t-r_t)^\top,\\
o_t &= S_t^\top q_t.
\end{aligned}
\]

Here all shapes are consistent: `k,e,α,b ∈ R^32`, `v,z,r,o,w ∈ R^64`, `S ∈ R[32,64]`.

Perform a second, independent scan over the reversed token order and reverse-align outputs to the original positions. This **bidirectional use is our adaptation**, not a benchmark established by the original causal LLM paper. Share or separate projections between directions as an ablation; start with independent direction-specific gates but allow a shared token input projection when it meaningfully saves compute.

Use short depthwise convolutions/SiLU and L2-normalized queries/keys if reproducing the paper's full token mixer [8]. Carry state only **inside a document** and reset per sample; prevent padded positions from affecting recurrence. Compute log-decay/critical recurrence accumulations in FP32 as needed. Fixed recurrent state per layer is `2*4*32*64 = 16,384` scalar values per document (ignoring kernel workspace).

Why use this when global retrieval exists? GDN-2 transports compressed associations across the text inexpensively. The retrieval head preserves the separate ability to inspect **individual distant source positions**.

### 3.5 SwiGLU (`F`) — stages 5, 10, 15 ONLY — user-locked budget

`512 -> 1024` for two inputs, elementwise gating, then `1024 -> 512` output:

\[
F(x)=W_o\left(\operatorname{SiLU}(xW_g)\odot(xW_v)\right).
\]

Matrix dimensions: `W_g,W_v ∈ R[512,1024]`, `W_o ∈ R[1024,512]`. Parameters ignoring biases: `3*512*1024 = 1,572,864` per stage, **4,718,592 across the whole encoder**.

**Agent rule:** do not insert an implicit FFN from the reference WNet/Transformer block after L/W/N/D. Our architecture intentionally has only three standalone SwiGLUs. Cite WNet as the source for the wavelet *operator*, not its original FFN schedule.

No hidden FFN follows L/W/N/D stages. This is an intentionally sparse nonlinear channel-mixing schedule to control model size. It must be ablated against 6 narrower FFNs and 3 wider FFNs; whether 3 suffice remains unverified.

---

## 4. Early/final source feature banks

After stage 5 obtain an oHC readout `H_early ∈ R[B,T,512]`; after stage 15 obtain `H_final ∈ R[B,T,512]`. Cache both for the entire denoising episode. Both banks are **source-only**: they have exactly `T` positions, one per source token. The 16 encoder relays (§2.1.1) are **not** read out into either bank and are **excluded from all pointer, entity, span and evidence candidates**; their vectors reach the banks only through the source states they wrote at stages 6 and 11.

Prepare **two distinct** global retrieval key/value banks using learned projections:

```text
K_early, V_early  : [B,8,T,64] each
K_final, V_final  : [B,8,T,64] each
```

Their value at source position `t` remains individually addressable. A feature *at that position* may already have mixed context, but the model has **not** pooled all 2048 tokens into one coarse wavelet summary before these reads. Optionally include a skip/concatenated projection of the original input embedding in `K_early,V_early`, which protects spelling and numerical evidence.

The early bank provides less-transformed lexical evidence; the final bank provides higher-level context. Project the banks **once**, do not recreate them on each diffusion step.

### 4.1 Mandatory **SPARSE GLOBAL ATTENTION**: two dedicated layers, not implicit reads — sources [22,23,24]

**This subsection is normative and MUST be implemented.** The baseline has **two** separate sparse-attention layers inside the relation-annotation denoiser: `SparseGlobalAttention1` and `SparseGlobalAttention2`. They execute **once per diffusion refinement iteration**. The 15-stage document encoder is evaluated once and cached; its attention stages (local-only stage 1 and the hybrid local + relay stages 6 and 11) do **not** provide exact global source-token retrieval. **The encoder relay bank is compressed document-wide communication inside the encoder; `SparseGlobalAttention1/2` are exact per-source-position reads conditioned on the evolving relation hypothesis, and their keys are the original source positions of the stage-5 and stage-15 banks, never the 16 relays.**

**What makes these layers sparse?** It is the *attention-matrix connectivity pattern*, not approximate search. Ordinary full document self-attention generates `T × T` query-key pairs. These two layers give only the `M` relation/annotation slots global query access to all `T` source positions; no document-token row attends globally to the other document tokens. They use standard, **exact softmax attention over the entire source** for those `M` rows. Hence they cost `O(MT)` attention-score work, not `O(T²)` for document self-attention. When `M` grows toward `T`, that cost advantage diminishes; chunk over `M` without dropping relation candidates.

The pattern is inspired by Longformer's designated global tokens [22] and ETC's global-local tokens [23]. **This is our asymmetric, relation-conditioned adaptation**, not a faithful copy of Longformer's *symmetric* global-token attention: document tokens do not attend back to relation queries, and we do not introduce any new source-text tokens. The standard Longformer implementation [24] is for algorithmic comparison, **not** a drop-in replacement for this asymmetric cross-attention.

| Sparse layer | Query positions | Key/value positions | Bank lifecycle | Role |
|---|---|---|---|---|
| `S1 = SparseGlobalAttention1` | `M` source-anchored relation slots | **all** non-padding document tokens | stage-5 `K_early,V_early` cached once | direct retrieval of less-transformed lexical/evidence features |
| `S2 = SparseGlobalAttention2` | `M` graph-updated relation slots | **all** non-padding document tokens | stage-15 `K_final,V_final` cached once | direct retrieval of deeper contextual evidence |

#### 4.1.1 Exact tensor contract, one diffusion iteration

Let `R_s ∈ R[B,M,512]` be the current relation-query states assembled from the current **masked annotation fields** (§6.3), and let the fixed document bank be `H_c ∈ R[B,T,512]`, for `c ∈ {early, final}`. Eight heads of width 64 are mandatory in the baseline.

```text
Relation-query states R_s            [B, M, 512]
S1 query projection and split         [B, 8, M, 64]
S1 early document K,V                 [B, 8, T, 64] each
S1 attention-score logical shape      [B, 8, M, T]  (NEVER [B,8,T,T])
S1 output + residual                  [B, M, 512]
Graph interaction output              [B, M, 512]
S2 query projection and split         [B, 8, M, 64]
S2 final document K,V                 [B, 8, T, 64] each
S2 attention-score logical shape      [B, 8, M, T]  (NEVER [B,8,T,T])
S2 output + residual                  [B, M, 512]
```

For `c=early` (layer `S1`) or `c=final` (layer `S2`), independently parameterize `W_Q^c,W_K^c,W_V^c,W_O^c ∈ R[512,512]` (one Q/K/V/O set **per** layer), with eight-head reshaping:

\[
Q^c = \operatorname{split8}(\operatorname{RMSNorm}(R)W_Q^c),\quad
K^c = \operatorname{split8}(H_cW_K^c),\quad
V^c = \operatorname{split8}(H_cW_V^c).
\]

For head `h`, relation slot `i` and document position `t`, compute **every valid** score:

\[
S^c_{b,h,i,t}=
\frac{\langle Q^c_{b,h,i,:},K^c_{b,h,t,:}\rangle}{\sqrt{64}}
+\operatorname{padmask}_{b,t},\qquad
\operatorname{padmask}_{b,t}\in\{0,-\infty\}.
\]

Normalize over the **document positions**, not over relation slots:

\[
A^c_{b,h,i,t}=\operatorname{softmax}_{t}(S^c_{b,h,i,t}),\quad
\operatorname{GlobalRead}_{c}(R)=
\operatorname{concat}_{h}\left(\sum_{t=1}^{T}A^c_{b,h,i,t}V^c_{b,h,t,:}\right)W_O^c.
\]

With residual update `R' = R + GlobalRead_c(R)`, the complete order is:

```text
R_s  -- S1: exact sparse global read (early bank) --> R_s1
R_s1 -- small relation-graph interaction ----------> R_sg
R_sg -- S2: exact sparse global read (final bank) --> R_s2
R_s2 -- ontology/pointer/evidence heads -----------> next soft annotation state
```

Do **not** insert a hidden per-layer SwiGLU after `S1` or `S2` without a separately approved architecture revision. The graph interaction between them already has its own nonlinear relation update (§6.4); the 3 standalone backbone SwiGLUs stay exactly 3.

#### 4.1.2 Masks, implementation, and cost

- Use **noncausal cross-attention**: both preceding and following source tokens are eligible, since the RE model processes existing text. Mask **padding** and invalid source positions, not distant tokens. Distinguish attention masks from the **annotation masks** refined by diffusion: neither `S1` nor `S2` corrupts the source tokens.
- **No key-side pruning** in the baseline: no top-k source key selector, LSH, centroid routing, random BigBird edges, pooled-window shortcuts, or Longformer full document self-attention. Those are separate ablations, not equivalent implementations.
- Implement the two layers with standard fused/streamed **Q-length-`M`, K/V-length-`T` cross-attention** (e.g. scaled-dot-product-attention); a special block-sparse kernel is **not required**. For attention-validation tests materialize scores of shape `[B,8,M,T]`; in the optimized kernel do not require storing that matrix. No `[B,8,T,T]` allocation is allowed.
- Prepare each document `K/V` bank **once per encoder run** and reuse it for all diffusion steps. In training, the cached bank must remain attached to autograd; “cache” must not silently mean `detach()`. Do not reuse projections across the two attention layers: they read different features and have separate parameters.
- If the source is empty/entirely padded, return an explicit invalid-input result; never softmax a row containing only `-∞`. If a sample has `M=0` relation slots, skip both layers and return zero annotations.
- If candidate count is large, process relation slots in chunks. This reduces memory while preserving all query-key comparisons and stable output ordering; it does **not** change the `O(MT)` arithmetic complexity.
- Both global layers perform **position-exact addressable reads**, not guaranteed correct factual extraction. All source positions are independently scored, but softmax still forms a weighted combination of the values. Quality must be established with source-pointer/evidence metrics and needle tests.

For `B=1`, `T=2048`, `M=32`, `H=8`, one sparse global layer performs `H*M*T = 524,288` scalar query-key scores (or `65,536` per head). Across **two layers** and **four denoising iterations**, that is `4,194,304` scalar scores in total. This is far cheaper in attention-score arithmetic than `T²` document self-attention per head per layer, but include learned Q/K/V/O projection cost and actual wall-clock kernel overhead in benchmarks. The `M×T` source-pointer/evidence heads (when used) have their own cost; they are **not** counted as additional sparse-attention layers.

#### 4.1.3 Mandatory acceptance tests for S1 and S2 — sources [22,23]

1. **Shape and connectivity:** for each layer independently assert query length `M`, source key/value length `T`, attention logits `[B,8,M,T]` if materialized, and output `[B,M,512]`. Assert there is no document-token-to-document-token global attention allocation.
2. **Exact mathematical reference:** compare each layer against a direct unoptimized scaled-dot-product reference on a tiny deterministic example, including masked padding, BF16/FP32 tolerance, gradient propagation to the query projection and both document feature banks.
3. **Remote needle/evidence retrieval:** put the correct trigger at several positions well outside the local window (early, middle, end of a 2048-token source) and provide relation queries designed to match it. Verify the corresponding source position can receive dominant attention and the correct evidence-pointer index can be returned. This tests access, not end-to-end extraction quality.
4. **Distinct-layer requirement:** independently perturb `H_early` and `H_final`, and verify only the corresponding sparse-attention read changes before subsequent computation. Disabling either layer must change its associated ablation outcome.
5. **No dropped candidates:** check identical outputs when `M` slots are processed in one batch versus exact chunks; variable `M`, zero-candidate samples, source padding, and multilingual byte-fallback offsets must be handled correctly.
6. **Budget regression:** assert attention-score work scales as `2*K_diff*H*M*T` and that the implementation neither creates a `[T,T]` attention matrix nor accidentally performs source-wide global self-attention.
7. **Source positions only, never relays (v1.3):** both layers run at every diffusion step with independent parameters, read the original stage-5 and stage-15 source banks, and stay source-position exact. Their key/value length is `T` source positions; the 16 encoder relays are never keys, values, pointer targets or evidence candidates.

**Agent stop rule:** if an agent cannot identify **two standalone modules named `SparseGlobalAttention1/2`**, with the source banks, full positional coverage, and per-step invocation demonstrated by tests, **the model is incomplete**. Naming some ordinary cross-attention in prose is insufficient.

---

## 5. Entities, candidate pairs and relation-slot embeddings

Given entity `i` with mention spans `m∈mentions(i)`, use start/end and attentive span pooling:

\[
\tilde e_{i,m}=W_e[h_{start};h_{end};\operatorname{AttnPool}(H_{span})],
\qquad e_i=\operatorname{MentionPool}_m\tilde e_{i,m}.
\]

Project to `e_i ∈ R^512`. Include entity type embeddings *only if known or sufficiently confident*. For a directed pair `(i,j)` form

\[
p_{ij}=W_p[e_i;e_j;e_i\odot e_j;\phi(i,j)]\in\mathbb R^{512},
\]

where `φ` encodes mention distance, direction, confidence, and (optional) known entity types. Swapping `(i,j)` must change the pair representation for directed relations.

Build candidate slots only for allowed/likely pairs, but never silently cap the dataset to 16 queries. In provided-entities mode, if all ordered pairs are possible, `M=n(n-1)`; candidate generation can be quadratic in entity count even if the attention layer is cheap. Evaluate candidate recall before denoising and chunk pairs in microbatches for large `M`. In source-boundary mode (§6.2.1) slots are relation queries, not entity pairs, and their count follows the length formula.

**Masked-pointer annotation contract [14] (end-to-end mode, EXP-004):** an unresolved subject/object field is a **mask in the annotation overlay** over four boundary pointers (subject start/end, object start/end), each a categorical distribution over the document's `T` source tokens plus `NONE`, followed by an in-piece byte boundary (§6.2.1). If the entities are supplied, these pointers are observed/deterministic and must not be resampled. Relation label state is `P_relation: [B,M,R]`. Optional trigger/evidence boundaries are predicted as `[B,M,T]` start/end logits and then mapped back to raw bytes. No field is allowed to hold a newly generated text string. An end-to-end pointer mode must not masquerade as the provided-entity baseline; test it separately.

**Default label space:** `R=64` labels inclusive of `NO_RELATION`, configurable by ontology. This design assumes mutually exclusive labels per directed pair. For multi-label schemas, replace categorical softmax with independent Bernoulli predictions and adapt constraints/state update accordingly. For open-schema extraction, replace a fixed class head with relation-description embeddings; that is a separate research variant and requires its own calibration.

---

## 6. Masked annotation diffusion **over already-existing text** — sources [9,10,14]

### 6.1 What is masked and what never changes

The document contains already-emitted **source bytes** `text_raw`; they never change. The tokenizer's `input_ids[B,T]` are computed once and **never replaced with `[MASK]` at inference**. Relation extraction is *not* masked-language-model reconstruction.

Construct `M` annotation slots **attached to that source**. Each slot can have these fields:

| Field | Grounding | Partially hidden state | Output |
|---|---|---|---|
| Subject | one source entity/span | `MASK_SUBJ_PTR` or observed pointer | source span/entity ID |
| Predicate | fixed ontology `R` | `MASK_REL` or soft label probabilities | ontology label (including `NO_RELATION`) |
| Object | one source entity/span | `MASK_OBJ_PTR` or observed pointer | source span/entity ID |
| Evidence | source token/span indices | `MASK_EVIDENCE` or soft boundary probabilities | original UTF-8 byte offsets |

In *provided-entities mode*, subject and object pointers are known; diffusion needs to fill the **predicate** and optionally evidence. In end-to-end extraction (EXP-004), diffusion fills **subject start/end, relation, object start/end and evidence together** over 4–8 refinement rounds, choosing boundaries among existing source positions only. This follows the **source-anchored token/span-linking perspective** of TPLinker [14]; **TPLinker itself is not a diffusion model**.

The mask symbols above are **internal embeddings/control flags for an annotation field**, never tokenizer special tokens and never replacements for input text. Do not construct a vocabulary-sized decoder or language-model loss.

### 6.2 Tensor contract

```text
immutable input_ids                    [B,T]           never decoded by RE model
source document features H_early       [B,T,512]       encoded once
source document features H_final       [B,T,512]       encoded once
source boundaries                      T tokens + NONE  every raw UTF-8 boundary of the piece selectable (§6.2.1)
annotation slots M                     variable         directed candidates
known pair features P (provided mode)  [B,M,512]       fixed candidate pairs
query features P (source-boundary)    [B,M,512]       query-index features, no entity pair (§6.2.1)
predicate state Z_rel(s)               [B,M,R]         soft distribution
boundary pointers Z_b(s), b∈{subject start, subject end, object start, object end}
  token part                           [B,M,T+1]       only if unobserved; index T = NONE
  byte part                            [B,M,L]         L = longest raw piece in bytes + 1
annotation visibility rho(s)           [B,M,F]         F=1..4 field-specific
relation query Q(s)                    [B,M,512]       refreshed each diffusion step
predicted relation logits              [B,M,R]         never [B,T,131072]
evidence boundary logits (optional)    [B,M,T]×2       select only source positions
```
For fully known entity IDs, the boundary pointers are observed and need not be scored. Never change the actual source bytes, silently truncate gold spans, or substitute generative decoding to avoid pointer scaling.

#### 6.2.1 Source-boundary pointers (EXP-004)

- **Four heads, whole document.** For each relation query, four pointer heads (subject start, subject end, object start, object end) score every valid source token of the query's document plus a learned `NONE`. Every query scores the full document: no ±128 windows, no key sampling, no candidate shortlist (§15.1 item 8). Score work is `O(M·T)` per head per refinement round; the measured cost is recorded with the experiment (`docs/benchmarks/exp004.md`).
- **Factorized start then end.** The end-head query adds the embedding of the start (the soft start distribution during refinement), so each subject or object span is scored start-then-end, never as a `T×T` matrix.
- **Boundaries inside a token piece.** A byte-offset head scores the raw UTF-8 byte boundaries of the chosen token piece (`L` = longest raw piece in bytes + 1 classes, invalid boundaries masked, including the empty offset of a byte-fallback piece) from the query, the chosen token's hidden state and sinusoidal per-byte position features. Training conditions it on the gold token; inference on the predicted token. The output is always a valid byte offset into the immutable source, and any surface text is sliced from that source. `NONE` is token index `T` with byte 0.
- **Query count.** `M(T) = max(64, ceil(T·10/29))` per document (`denoiser.source_queries`: `minimum = 64`, `density_numerator = 10`, `density_denominator = 29`; exact integer ceiling, no upper cap). `10/29` is the nearest-rank 99.9th percentile of the gold-relation count per source token, measured on training data only (11,915,691 training rows, exact production NFC + SentencePiece lengths; 125 over-length rows excluded, none empty, 11,915,566 eligible). Coverage is 11,914,889 / 11,915,566 = 99.9943%; 677 training documents exceed the rule and their 79,608 extra gold triples get zero loss, never negative targets. Counts: 64 for `T ≤ 185`, 177 at `T=512`, 707 at `T=2048`, 1413 at `T=4096`. A floor-aware alternative `35/1691` (64 queries up to 3,092 tokens) was considered and rejected because it stays near 64 for typical lengths. Record: `PLAN.md` EXP-004 and `runs/exp/exp004-20261018/query-distribution.json`. Query inputs are fixed sin/cos features of the query index through a learned projection plus a common learned vector, so there is no fixed-size learned query table.
- **Unchanged structure.** The encoder and both `SparseGlobalAttention1/2` layers are structurally unchanged; the pointer heads read `H_final` after `S2`.
- **Provided entities on the same path.** The provided-entities mode runs the same four boundary fields, all observed and fixed (`rho = 1`) to the token and in-piece offsets of the first mention of each supplied entity; its pair features keep all-mention pooling, outputs keep the supplied entity IDs and mention alternatives, and trusted entity facts and type masks apply in every round and at the end. The proposed mode uses learned query features with all four fields masked and builds its final mention graph from the resolved byte intervals. There is no separate entity-bank pointer branch.
- **Repeated mentions.** Mentions are never merged because their text is identical (distinct entities can share a name). Outputs are mention-level triples with byte offsets; which facts are output, which output facts are duplicates and which mentions belong to one entity are decided by the learned heads of §6.2.2. Scoring maps mentions to gold entities with the exact alias matcher; energy and ontology (Wikidata) rules apply per output triple.
- **Training.** Queries are matched one-to-one to gold triples by Hungarian matching on relation NLL + four boundary-token NLLs + four gold-token-conditioned byte NLLs, computed from the final refinement round's outputs (detached for the matching); the matched losses are then taken on those same outputs of the single attached 4–8 round chain. Gold is the set of unique positive `(subject entity, object entity, label)` triples with evidence alternatives collapsed, plus explicitly rated `NO_RELATION` labels from any source (absent Re-DocRED pairs are not synthesized). For each entity the cost takes the minimum over its exact annotated mentions, with start and end always taken from the same mention, and the winning mention is the target of the matched query's start, end and byte-offset losses; relation and evidence losses complete the matched query. Unmatched queries get `NO_RELATION` relation loss only on exhaustively annotated Re-DocRED documents (pointer and evidence losses zero) and zero loss elsewhere; if a gold endpoint cannot be represented as a byte boundary, that document's unmatched negatives are disabled (a missed gold relation is never a negative) and the case is logged. Gold relations beyond the query count have zero loss. An auxiliary mention-boundary loss on Re-DocRED (weight 1) uses every raw annotated mention, linked to a relation or not: each mention's likelihood is the average, over all queries and both roles (subject, object), of the probability that the four pointer heads produce its exact start token, start byte, end token (conditioned on the start) and end byte (§8.1). Other sources get no mention-boundary loss and no absence targets. Losses are per-document means divided by the logical document count. Training documents are assigned deterministically, half to the provided-entities mode (pointers as fixed inputs) and half to source-boundary queries. The joint loss feeds the model's own predictions back into every refinement round, which is how this training meets the §8.1 exposure-bias requirement; it uses no separate self-conditioning fraction ramp.
- **Trainable parameters (phase 2).** The text encoder trains at learning rate `1e-5` and the denoiser, relation head, new pointer heads and the §6.2.2 output heads at `2e-4`. The pair encoder (provided mention and pair-feature parameters) stays frozen, as in earlier phase-2 training, while gradients still pass through its features to the encoder; the energy model remains trainable. Phase-1 pair training is unchanged.

#### 6.2.2 Learned output heads (EXP-004-A1, approved by the user on 19 October 2026)

Four learned heads replace four fixed output rules of the source-boundary decoder. They train jointly with the §6.2.1 objective in phase 2, at the denoiser learning rate, and `extract` and `eval_modes` use them by default. Each is an MLP with two hidden layers of width 512, GELU, LayerNorm and dropout 0.1. Its inputs use probabilities or logits, never both. Every decision is a learned sigmoid at 0.5 or a softmax argmax; there are no hand-set cutoffs. Unknown targets have exactly zero loss and gradient: explicit `NO_RELATION` from any source is a known label, unlabelled pairs are known negatives only on exhaustive Re-DocRED documents, and an ambiguous or unknown alias mapping never becomes a negative. All head work runs as batched tensor operations over one flattened list per physical mode (candidates, facts or mention pairs, gathered by flat indices; fixed execution tiles allowed). There are no per-document or per-pair neural forwards and no `[Q,Q,width]` tensors.

| Head | Replaces | Inputs | Output and decision | Training target |
|---|---|---|---|---|
| `BoundaryPairScorer` | independent start/end argmax, with end-before-start pairs dropped | per query and role (subject, object): top-8 start × top-8 end source tokens = 64 candidate spans plus `NONE`; reversed, cross-document and invalid raw/UTF-8 spans masked. Per candidate: final query hidden state (after the graph and global reads), start- and end-token hidden states, mean interior hidden state (prefix sums), start/end log-probabilities, width-bucket embedding, byte-offset head probabilities | two hidden layers of 512 per candidate, then one 4-head width-512 self-attention layer over the 65 candidates of the query and role (`[B·Q·2, 65, 512]`, masks on keys and outputs), residual + LayerNorm, score projection, softmax over 65 options; the decoder takes the argmax | marginal cross-entropy of the gold-span event, `−log Σ p(option)` over every option that matches a raw gold span, so any correct representation suffices; zero loss when none matches or the target is unknown (never a `NONE` target). Gradients may reach the encoder. Provided-mode boundaries stay fixed |
| `FactOutputDecider` | "output if relation ≠ `NO_RELATION` and no pointer is `NONE`" | query hidden state, full native relation probability vector, actual local energy per native relation, chosen `BoundaryPairScorer` option probability and `NONE` mass for both spans (fixed one-hot values for supplied boundaries), byte probabilities, entropies, energy terms, span widths and distance; all detached from the main graph (input width `H + 2R + 27`) | sigmoid; output the fact when ≥ 0.5 | 1 if the decoded fact matches a gold triple exactly (alias level); 0 if known wrong (wrong relation on a rated pair, or any unmatched output on an exhaustive Re-DocRED document); zero loss if unknown. Loss: BCE plus a per-batch soft-F1 term, so the operating point is learned |
| `DuplicateFactDetector` | "merge only if byte spans and relation are identical" | pairs of a document's output facts: symmetric features `[a+b, abs(a−b), a⊙b]` of per-fact representations (query hidden state, pooled span hidden states, relation probabilities), plus subject/object span IoU, byte distance and a same-relation flag | sigmoid ≥ 0.5 links the pair; linked facts form connected components and each keeps the fact with the highest `FactOutputDecider` probability (ties to the lower source index) | 1 if both outputs match the same gold triple; 0 if they match different known gold triples; zero loss otherwise |
| `SameEntityLinker` | "never group mentions" | pairs of a document's output mentions: symmetric features of the pooled span representations (start, end, interior mean), plus exact match, case-folded match, character 3-gram Jaccard, initials/acronym match, token distance and type probabilities when present | sigmoid ≥ 0.5 links the pair; connected components become entity IDs on every output fact, and each mention keeps its own byte offsets | Re-DocRED entity clusters (exhaustive: same cluster 1, different 0); other sources: two mentions mapped to the same gold entity 1, to different known entities 0, otherwise zero loss |

**Boundary first-layer execution.** The existing first linear parameter matrix is sliced by input feature: query, start token, end token, strict-interior mean, width embedding and five scalar features. Query projections run once per scored role; start/end source projections and masked interior-token projections run once per context, shared across all candidate tiles and score-gradient policies. Interior prefix sums are formed from the projected tokens, not projected cumulative source sums, to avoid amplifying cancellation error for late short spans. All 65 width-bucket embeddings are projected once. Candidate contributions are summed before the unchanged bias, GELU, LayerNorm and dropout; both dropout calls retain their original `[execution_roles × 65, 512]` shape and order, including invalid options and padded roles. Prediction-only scoring reads detached projection values, while supervised scoring retains encoder, query and parameter gradients. Checkpoint parameters and FP32 precision are unchanged; linear reassociation can change FP32 rounding. Vendored `cubek-matmul` retains IEEE FP32 rather than converting ordinary F32 matrix products to TF32 (`multi_level/definition/blueprint.rs::adjust_dtypes`). The CPU and gated CUDA regressions compare late one-to-three-token spans at row lengths 512 and 4096 against a host FP64 reference and the original dense path.

Unused source rows are masked before the reusable source matrix products, so zero backward adjoints never multiply unused NaN/Inf operands. The original source tensor remains available for differentiable selected-span pooling; genuinely used nonfinite source values are not replaced.

Counting a multiply-add as two FLOPs, with hidden/output width 512, `R` real roles, `E` execution roles (summed across the existing power-of-two tiles), `B` source rows and `T` tokens per row, the first-layer matrix products change from `2 × 512 × 65E × 2085` to `2 × 512 × [512(R + 2(BT+1) + BT) + 65×32 + 5×65E]` FLOPs. Candidate assembly additionally uses eight scalar operations per output element (interior subtraction/division, five contribution additions and bias); the FP32 prefix cumsum now follows the token projection and has the same width 512. For the illustrative all-predicted `B=1, T=512, R=354, E=384` context, first-layer matrix products fall from 53.291 to 1.122 GFLOPs (97.89% fewer), plus 0.102 GFLOPs of new option assembly. This is an arithmetic count, not a measured runtime improvement; later MLP/attention layers are unchanged.

`NONE` remains an explicit answer, so no learned decision can invent a source span; byte grounding, source immutability, the hard Wikidata rules and the source-only global reads (§4.1) are unchanged. The pairwise heads are exactly symmetric under swapping the pair. Parameter counts are recorded with the experiment (`docs/benchmarks/exp004.md`). Deviation record: `PLAN.md` §3 EXP-004-A1.

**Modes.** `FactOutputDecider` and `DuplicateFactDetector` run in both modes. `SameEntityLinker` runs at inference only in the proposed mode; in the provided-entities mode the supplied entity IDs and clusters stay fixed. There is no implicit merge, link or triple de-duplication by byte equality: connected components of the pairwise heads decide. Subject/object equality of span or entity alone never drops a fact; only a relation-specific hard rule can repair it (final projection, `docs/references/guidance.md`). **Output.** Every output fact carries the raw byte spans of its subject and object mentions (`subject_span`, `object_span`; §9). In the proposed mode these are the spans `BoundaryPairScorer` chose. In the provided-entities mode the boundaries stay fixed at the existing input pointer state, i.e. the first supplied mention of the entity that has an ordered raw token representation (normally its first mention); (explicit user decision under EXP-004-A1) these observed roles get no candidates and no `BoundaryPairScorer` or byte network forward: the supplied source span enters directly with fixed one-hot values (option probability 1, `NONE` mass 0, byte probability 1, entropy 0; an observed `NONE` gets `NONE` mass 1), its source pooling keeps its gradients, no alias is selected, and no learned confidence is produced for a supplied boundary (in the extraction report, each slot's `boundary_selected_options` (one entry per role, subject and object) is null for an observed role and holds the 65-option index only for a learned role). The entity's other mentions stay in the entity inventory for grouping and the `SameEntityLinker` loss. Entity groups are listed separately with all their member mentions, and grounding verification checks that each fact span belongs to the entity group it references. **Partial roles in training.** A supplied entity bank can sit next to an unobserved role (when the teacher endpoint is unavailable). The subject and object roles are observed independently: each available supplied span fixes its own start and end, even when the other role is unavailable, and an affected query is counted once as unavailable even when both are missing (no `NONE` negative or alignment fallback). Only the roles that are actually observed bind provided aliases and facts. An unobserved role is still predicted and creates its own source mention with unknown entity facts; it is never forced to `NONE` or to the original slot's entity ID. For the affected queries the `FactOutputDecider` energy pair context uses the actually decoded spans; fully observed provided context is unchanged. The provided-mode energy ranking keeps the original rated pairs, given IDs and native relation supervision: when any role is scored it computes the original local energy projection of the provided pairs once (in FP32), separately from the decoded-span context, and when no role is scored it reuses the feature projection. No label is dropped and no substitute network path is added. **Scorer training.** Only unobserved roles are scored. The cross-entropy uses a per-scored-role known mask: roles with a known target run the scorer with gradients, and unobserved roles with an unknown target (still needed so the other three heads can decode) run without recorded gradients on the same training device, with dropout kept.

#### 6.2.3 Retained answers and outcome-trained remasking (EXP-004-A3)

`RefinementDecider` separates acceptance/replacement from remasking. Every real slot receives eight actual denoiser calls in training, extraction and validation. There is no settled head, frozen-slot execution or early exit.

- **Retain:** accept a coherent relation, subject span, object span or evidence span into an empty field; replace a different retained value only through the learned replacement decision. Cache genuine writing-call statistics separately from the editable proposal. Model-retained values never become externally observed.
- **Remask:** after calls 1–7, predict next-proposal correctness separately for keeping and hiding each of the six fields. Choose hiding only when its predicted outcome is greater; ties keep. Hide the retained input too, without erasing its answer. Supplied boundaries are immutable. After call 8, acceptance/replacement still runs, but remasking does not.
- **Learn outcomes:** independently flip eligible training actions with probability 0.05 using a recorded, packing-independent stream. Supervise only the taken action's logit from the next raw proposal. A fixed call-1 assignment defines policy targets; content losses retain call-8 assignment. Log assignment disagreement. Coherent complete-span correctness accepts every valid mention alternative. Unknown annotations contribute no loss; negatives follow the existing exhaustive Re-DocRED/explicit-rating rules.

The two-layer width-512 GELU/LayerNorm/dropout-0.1 trunk receives the post-S2 hidden vector, an eight-row width-512 round embedding and 112 features. Separate projections emit eight acceptance/replacement and twelve keep/remask outcome logits. The trunk runs before acceptance and again on the updated retained state for outcomes: eight acceptance forwards and seven outcome forwards. Its parameter count is `512H + 599060`, plus `4H` zero-initialized retained-context marker parameters in the denoiser.

All four output heads remain. A retained subject/object restricts the 65-option layout to its exact span and NONE and remains learned/scored, not supplied. If no candidate matches a known gold span, boundary loss is zero, not an invented NONE target. Retained relation/evidence values are fixed; terminal decisions and hard rules may reject but never silently replace them. Retained NO_RELATION has no fact row. The original source remains immutable.

Raw content losses train all eight proposals. Acceptance learns current correctness; replacement learns only cases where new and retained correctness disagree. Keep/remask losses are separate means over known taken-arm outcomes. These are one-call expected outcomes under the current joint policy, not paired counterfactuals, final-F1 estimates or guaranteed improvements.

Validation reads eight real snapshots without additional denoiser calls and reports per-round strict F1, acceptance/replacement/retention, eligible and taken actions, and throughput. Existing fact-score/raw-gate diagnostics and strict proposed-mode checkpoint selection remain; nothing is fitted on test data. Native policy is `learned_output_heads_v3`; v2 requires explicit verified import preserving compatible weights, Adam, loader and LR state. Tensor layouts, padding guards, paper distinctions and verification limits: `docs/references/refinement.md`.

### 6.3 Soft embedding of masked annotation fields

For a categorical field `f` with legal values `v`, let `Z_{s,i,f}` be its current simplex distribution and `rho_{s,i,f}∈[0,1]` its visible/soft-progress fraction. Construct the input representation of that field as

\[
u_{s,i,f}=(1-\rho_{s,i,f})E_{\mathrm{MASK},f}
+\rho_{s,i,f}\sum_v Z_{s,i,f,v}E_{f,v}.
\]

`f=relation` uses ontology-label embeddings `E_rel[R,512]`; `f=subject/object boundary` uses the expected `H_final` feature of the source token under the current boundary distribution (`NONE` has a learned embedding), not subword-vocabulary entries. Observed fields use `rho=1` and are immutable. Masked fields can progress from `rho=0` to `rho=1` while remaining revisable.

The relation-query embedding is:

\[
q_{s,i}=\operatorname{RMSNorm}\left(p_i + \sum_{f\in\mathrm{masked/observed}}W_f u_{s,i,f}+E_{\mathrm{step}}(s)\right).
\]

This adapts **Soft-Masked Diffusion** [9], which mixes a mask embedding with model-predicted token embeddings, to **fields labeling or pointing into fixed source text**. It is *not* the paper's original token-generation objective. Similarity to x-Prediction Flow [10] is at the **revisable/asynchronous partial-progress level only**; do not describe this as implementing its exact ODE/scheduler unless implementing and separately benchmarking that formulation.

### 6.4 One iteration: two mandatory **sparse global-attention layers** (see §4.1)

**A — SPARSE GLOBAL ATTENTION #1 (`S1`): early lexical/source evidence (full specification §4.1):**

\[
a_i=q_i+\operatorname{CrossAttn}_1(q_i,K_{early},V_{early}).
\]

**B — small relation-graph interaction:** connect slots sharing an entity or known ontology factor. One graph-neighbor attention/update passes candidate relation features among slots. Limit the neighbor cap only after validating graph coverage. Unlike text generation, this interaction changes the **annotation predictions**, not the document.

**C — SPARSE GLOBAL ATTENTION #2 (`S2`): deeper contextual evidence (full specification §4.1):**

\[
b_i=\hat a_i+\operatorname{CrossAttn}_2(\hat a_i,K_{final},V_{final}).
\]

`K_early/V_early` and `K_final/V_final` each have shape `[B,8,T,64]`; all valid token positions are eligible. These are **two dedicated sparse-attention layers** with independent Q/K/V/O parameters, distinct query inputs and banks; they are **not** window attention duplicates, ordinary Longformer source-wide self-attention, or approximate centroid routing. The sparsity lies in which rows get global access (`M` relations, not `T` document tokens). Cache both document banks across diffusion iterations; see normative §4.1.

The encoder's 16 global relays (stages 6 and 11) are **not** a substitute for `S1`/`S2`: relays carry compressed document-wide context into the source states during encoding, while `S1`/`S2` look up individual original source positions at every refinement step; the relays never appear in `K_early/V_early` or `K_final/V_final`.

**D — annotation output heads:**

\[
\ell^{rel}_{s,i}=W_{rel}\operatorname{RMSNorm}(b_i)+c, \qquad \ell^{rel}\in\mathbb R^{B\times M\times R}.
\]

When pointer fields are unresolved, the four boundary heads of §6.2.1 score `b_i` against every source token plus `NONE`, yielding `[B,M,T+1]` per boundary, followed by the in-piece byte head `[B,M,L]`. Evidence start/end scores compare `b_i` against *source tokens* and return `[B,M,T]` per boundary. No text-string distribution is ever produced.

### 6.5 Masked-field partial progress and uncertainty

For each masked categorical field independently,

\[
\hat Z_{s,i,f}=\operatorname{softmax}(\ell_{s,i,f}/\tau_s),\qquad
Z_{s+1,i,f}=(1-\eta_{s,i,f})Z_{s,i,f}+\eta_{s,i,f}\hat Z_{s,i,f},
\]

\[
\rho_{s+1,i,f}=\operatorname{clip}(\rho_{s,i,f}+\delta_{s,i,f},0,1).
\]

The updates are over **relation labels and source pointers**; it is never a reverse process predicting missing text tokens. For observed pointers, use `eta=delta=0`, `rho=1`, and freeze values. At inference initialize masked fields from legal priors or `MASK` embeddings; do **not** reveal gold annotations.

Current policy (EXP-004-A3): progressive proposal visibility with `eta=0.5`, separate retained answers, and the learned acceptance/replacement and keep/remask outcome decisions of §6.2.3. Every real slot runs all eight calls. Remasking does not erase retention; no slot freezes or exits early.

### 6.6 Invariant and performance requirements

- **Exact input invariant:** `sha256(text_raw_before)==sha256(text_raw_after)` and `input_ids` unchanged across *all* denoising passes.
- **No text head:** output logits may be `[B,M,R]`, `[B,M,T+1]`, `[B,M,L]`, `[B,M,T]`, but never `[B,T,V]` with `V=131072` for text generation.
- **Grounding invariant:** every subject, object, or evidence pointer refers to a valid span in the **original source bytes**; ungrounded entities must be rejected or marked absent, never verbalized.
- **Padding and inactive values (numerical contract, EXP-004):** padded, inactive, unused or fully hidden positions and branches are replaced by finite zeros (or skipped) **before** any projection, matrix product, normalization, prefix sum, log or entropy, never by multiplying with a zero mask afterwards, because `0 × NaN` and `0 × Inf` are not zero. Decisions use boolean masks, not numeric mask products. Real, active values are never clamped or replaced, and an invalid real probability stops the run instead of being repaired. This applies to the encoder (oHC stream initialization, wavelet, Lngram, local and relay attention, GDN-2), entity and pair features, the denoiser and its update, `RefinementDecider`, the pointer entropy, the learned output heads and the energy terms; the per-component tests are in `PLAN.md` §7.
- **Runtime:** `T=2048`, `M=32`, `K_diff=8` implies `32*2048=65,536` scores per head per global read; `2*8*65,536=1,048,576` per head across denoising. Count projection cost, eight attention heads and the separate acceptance/outcome forwards.
- **Ablation:** compare annotation-label-only denoising with pointer+label denoising under identical gold/predicted entity availability.

This is a discriminative, source-anchored, iterative extraction system. Its use of the word *diffusion* refers to a trained masked annotation corruption/refinement process, **not** to text generation.

---

## 7. Energy guidance versus exact constraints

These are different mechanisms. Begin without the energy, then add it. **Decision (user, 19 October 2026, EXP-004):** the mandatory hard rules of §7.2 (validated source rules with their declared exceptions) are always enabled and cannot be switched off by configuration or command line; only the soft energy of §7.1 is switchable (on/off).

### 7.1 Soft graph energy

The graph state `Z` here means the source-anchored annotation posteriors (relation labels and, when applicable, source-span pointers), **not a distribution over newly generated words**. All guidance operations must preserve the immutable source-text constraint.

Construct a differentiable `E_φ(X,Z)` from entity vectors, candidate-pair representations, and the soft relation distributions. Use factorized local terms plus small graph/neighborhood terms:

\[
E_\phi(Z\mid X)=\sum_i E_i(Z_i,e_i,X)+\sum_{(i,j)\in\mathcal E_R}E_{ij}(Z_i,Z_j,X)+E_{small\ graph}(Z,X).
\]

Low energy means high joint plausibility. For soft guidance, one first-order correction is

\[
Z'_{s,i}=\operatorname{softmax}\!\left(\ell_{s,i}-\lambda_s\nabla_{Z_{s,i}}E_\phi(Z_s\mid X)\right).
\]

Then use `Z'` in the partial-progress update. This is **a proposed approximate logit correction**, not exact energy-conditioned sampling. Tune `λ_s`, prevent overconfident incorrect constraints from destroying recall, and benchmark the extra backward/gradient computation. An alternative is to score and rerank 2–8 finished candidate relation graphs with the energy function, avoiding gradient guidance inside every step.

The sequence-level EBM literature motivates global energy correction of discrete diffusion [11]. In RE, factorized terms are easier to make interpretable than an opaque second full Transformer.

### 7.2 Exact / symbolic constraints

Rules may enforce directionality/inverse compatibility, entity-type domains and ranges, mutual exclusions, and relation cardinalities **when the ontology really defines them as hard facts**. Examples:

- `BORN_IN(person, location)` rejects candidate pairs of incompatible known types.
- A relation declared strictly antisymmetric cannot hold in both orientations.
- A pair assigned a single-label ontology cannot simultaneously take two mutually exclusive labels.
- Optional document/schema-specific functional constraints should be enabled only when justified.

Do **not** encode fallible world knowledge as inviolable syntax. Predicted entity types are uncertain; hard exclusion from a mistaken entity tag can only hurt recall. Some natural-language relations that look asymmetric or transitive have exceptions in the annotation ontology.

Represent valid label assignments by `C(Z)` and, at final decoding, enforce `C(R)=true` with factor elimination or a small constraint solver when tractable. **FactorDLM** provides a related factor-graph exact-conditioning approach for discrete diffusion, with computational complexity exponential in induced constraint-graph width [12]. A densely connected graph of dozens of relations is not automatically cheap or exactly projectable.

Practical levels:

1. **Level 0:** no guidance; calibrated soft diffusion.
2. **Level 1:** type-compatible logit masks plus simple local mutual exclusions.
3. **Level 2:** learned energy in the final ranking pass or every later denoise step.
4. **Level 3:** exact joint solver on small sparse constraint components only; fall back to Level 1/2 on dense components with a clear status flag.

---

## 8. Training objective and schedule

### 8.1 Objective

Given gold source-anchored annotation labels `r*` and fixed input text, train by corrupting/masking **annotation fields**, not original token IDs. For the baseline, relations are the masked categorical targets and subject/object pointers are observed. Define:

\[
\mathcal L_{RE}=\mathbb E_{s,\mathrm{corruption}}\left[-\sum_{i\in\mathrm{eligible}}\omega_i\log \hat Z_{s,i,r_i^*}\right].
\]

Use strong class-imbalance handling for `NO_RELATION` (negative sampling/weighting) **without removing informative hard negatives**. Evaluate on the true class prevalence, not an artificially balanced dev set.

For end-to-end source-boundary slots (EXP-004, §6.2.1), additionally optimize boundary pointer log-likelihoods for matched queries and a mention-boundary loss:

\[
\mathcal L_{ptr}=-\sum_{i\in U}\sum_{b}\Big[\log P_b(t^*_{i,b}\mid X)+\log P_b(y^*_{i,b}\mid t^*_{i,b},X)\Big],\qquad
\mathcal L_{span}=\frac{1}{N_{\mathrm{doc}}}\sum_{\mathrm{doc}}\frac{1}{|\mathcal M_{\mathrm{doc}}|}\sum_{m\in\mathcal M_{\mathrm{doc}}}-\log\Big[\frac{1}{2Q}\sum_{q}\sum_{r\in\{\mathrm{subj},\mathrm{obj}\}}\sum_{(t_s,y_s,t_e,y_e)\in A_m}P^{r}_{q,\mathrm{start}}(t_s)\,P^{r}_{q,\mathrm{start}}(y_s\mid t_s)\,P^{r}_{q,\mathrm{end}}(t_e\mid \mathrm{start})\,P^{r}_{q,\mathrm{end}}(y_e\mid t_e)\Big],
\]

where `U` contains only matched queries with **unobserved** fields, `b` runs over subject/object start/end, `(t*, y*)` are the token and in-piece byte of the winning gold mention (the exact mention with the lowest matching cost, start and end from the same mention). In `L_span`, `M_doc` is every raw annotated mention of an exhaustively annotated Re-DocRED document (linked to a relation or not), `A_m` its valid exact token/byte representations, `Q` the document's query count, and `N_doc` the logical document count; the sum is computed with a stable log-sum-exp over the existing pointer heads. Do not add any autoregressive next-token / vocabulary reconstruction loss to the RE objective.

Optional terms after the base model works:

\[
\mathcal L=\mathcal L_{RE}+\lambda_{ptr}\mathcal L_{ptr}+\lambda_{span}\mathcal L_{span}+\lambda_{NER}\mathcal L_{NER}+\lambda_E\mathcal L_{energy\ rank}+\lambda_C\mathcal L_{soft\ constraint}+\lambda_{cal}\mathcal L_{calibration}.
\]

The energy ranking loss can compare a gold graph with corrupted, plausible-looking graph proposals, e.g.

\[
\mathcal L_{energy\ rank}=\operatorname{softplus}\left(m+E_\phi(R_{gold})-E_\phi(R_{neg})\right).
\]

**Noise/data mismatch warning:** training only with perfect gold partial states but inferring on previous model predictions causes exposure bias. Include self-conditioned training: during some minibatches run a first no-gradient prediction, corrupt/soften it, and train a later refinement step on that realistic intermediate state. Schedule the fraction of self-conditioned examples upward only after supervised convergence. (EXP-004 replaces this schedule: its phase-2 objective, used by production training and by synthetic `train --phase 2`, feeds the model's own predictions back into every refinement round of the joint loss, §6.2.1. No training path uses the fraction schedule.)

### 8.2 Suggested phases

| Phase | Trainable modules | Target |
|---|---|---|
| 0 | tokenizer + embedding/encoder pretraining, if training from scratch | multilingual representation quality; ensure coverage and span alignment |
| 1 | 15-stage encoder + simple supervised relation head | strong non-diffusion baseline / learned entity features |
| 2 | relation denoiser + cross-attentions + graph mixer | teacher-corruption partial-state supervision; 4 steps |
| 3 | full network (optional), self-conditioned denoiser | realistic revisable errors; compare 4/6/8 steps |
| 4 | graph energy, calibrated constraints | reduce contradictions without losing RE recall |
| 5 | optional xHC research branch | only if oHC baseline has a measurable limitation |

If a **pretrained multilingual encoder** is available, compare using it as a frozen teacher/distillation source against training this unusual hybrid encoder from scratch. Tokenizer coverage alone will not supply multilingual semantics.

### 8.3 Optimization defaults (to tune)

- AdamW, initial scratch learning rate around `2e-4`, warmup then cosine; lower learning rate (`1e-5`–`5e-5`) for pretrained/fine-tuned components.
- Weight decay `0.05`; gradient clipping `1.0`; BF16 matmuls, FP32 norm and sensitive GDN decay/scan accumulations.
- Dropout `0.05–0.10` with stronger regularization only if indicated.
- Mixed-language minibatches or temperature-balanced language sampling; prevent underrepresented scripts from being ignored.
- Bucket by tokenizer length and candidate-pair count; pack only with strict document-separation masks and recurrent-state resets.
- Save vocabulary model, normalization/alignment code version, ontology version, label ordering, relation-slot corruption schedule, random seeds, and all ablation toggles.

---

## 9. Non-generative inference contract and output — source [14]

The model is explicitly **post-hoc / source-anchored**: it can read text that has already been emitted by an upstream LLM or any other source. It must not produce replacement text. ``extract_relations`` returns **annotation pointers and labels**; optional human-readable snippets are produced only by slicing the preserved raw UTF-8 bytes.

```text
function extract_relations(text_raw, optional_entity_mentions, ontology):
    immutable_snapshot = bytes(text_raw)
    prepared, offset_map = normalize_NFC_with_raw_byte_mapping(text_raw)
    input_ids, token_offsets = tokenizer.encode_with_offsets(prepared)
    frozen_ids = copy(input_ids)

    H_early, H_final = encoder_once(input_ids)  # exactly 15 computational stages
    if optional_entity_mentions:
        assert every_span_points_to_immutable_snapshot(optional_entity_mentions)
        entities = pool_mentions(H_final, optional_entity_mentions, offset_map)
        annotation_slots = make_masked_annotation_overlay(directed_pairs(entities))
    else:
        annotation_slots = make_source_boundary_queries(M(T))   # EXP-004, §6.2.1
    # Each overlay slot contains pointers into original text + masked label/evidence fields.

    K1,V1 = project_and_cache(H_early)
    K2,V2 = project_and_cache(H_final)
    pair_base = encode_pair_or_query_features(annotation_slots)
    Z = init_masked_annotation_distributions(annotation_slots, ontology)
    rho = init_field_visibility(annotation_slots)  # observed pointers visible/frozen

    for step in 1..K_diff:
        q = build_queries_from_pair_features_and_soft_annotation_masks(pair_base, Z, rho, step)
        q = pre_norm_residual(q, cross_attention_all_source_positions(q,K1,V1))
        q = graph_neighbor_interaction(q, annotation_slots)
        q = pre_norm_residual(q, cross_attention_all_source_positions(q,K2,V2))
        rel_logits = ontology_label_head(q)              # [B,M,R], NOT text tokens
        if unresolved_boundary_pointer_fields(annotation_slots):
            ptr_logits = boundary_heads_all_source_tokens(q, H_final)  # 4 × [B,M,T+1], start-conditioned end, + in-piece byte [B,M,L]
        evidence_logits = optional_source_evidence_boundary_heads(q, H_final)
        Z, rho = update_masked_annotation_fields(Z, rho, rel_logits, ptr_logits,
                                                 evidence_logits, step)
        Z = optionally_apply_graph_energy_and_validated_constraints(Z)

    graph = decode_source_anchored_annotations(Z, annotation_slots, ontology)  # source-boundary mode: §6.2.2 heads choose spans
                                                                               # (BoundaryPairScorer), output facts (FactOutputDecider),
                                                                               # link duplicates (DuplicateFactDetector) and group
                                                                               # mentions into entities (SameEntityLinker)
    assert bytes(text_raw) == immutable_snapshot
    assert input_ids == frozen_ids
    assert all_mention_and_evidence_spans_slice_from(immutable_snapshot, graph)
    return annotation_ids_labels_probabilities_offsets_only(graph)
```

**Output JSON (illustrative).** The two span offsets are in original UTF-8 byte coordinates. Any UI can display the source substring by slicing `text_raw`, not by asking the RE model to generate it.

```json
{
  "source_id": "doc-001",
  "source_text_unchanged": true,
  "entities": [
    {"id": "e1", "span": {"start_byte": 0, "end_byte": 5}, "mentions": [{"start_byte": 0, "end_byte": 5}]},
    {"id": "e2", "span": {"start_byte": 14, "end_byte": 18}, "mentions": [{"start_byte": 14, "end_byte": 18}]}
  ],
  "relations": [
    {
      "subject_entity_id": "e1",
      "subject_span": {"start_byte": 0, "end_byte": 5},
      "predicate_id": "FOUNDED",
      "object_entity_id": "e2",
      "object_span": {"start_byte": 14, "end_byte": 18},
      "fact_probability": 0.91,
      "raw_score": 0.87,
      "calibration_status": "uncalibrated_fact_head",
      "evidence": [{"start_byte": 6, "end_byte": 13}],
      "fields_resolved_from_masks": ["predicate", "evidence"]
    }
  ]
}
```

For the source text `Alice founded Acme.` the entity spans resolve to `Alice` and `Acme`, and evidence `[6,13)` resolves to `founded`. Each entity lists all its member mentions under `mentions` (always present, primary span first). `subject_span` and `object_span` are the mentions this fact actually uses; each must belong to the entity it references (§6.2.2). Under EXP-004-A1, `fact_probability` is the raw `FactOutputDecider` sigmoid, `raw_score` is the selected relation label's probability, and no calibrated `confidence` is emitted (`docs/references/calibration.md`). The example is a schema illustration, not a predicted output. `source_text_unchanged` must be verified, not merely asserted by a model. No text decoder is used at any step.

---

## 10. Evaluation plan and falsifiable ablations

**Primary metrics:** source-grounded subject/object pointer accuracy, annotation-mask recovery accuracy, raw UTF-8 offset exact-match, source-byte immutability (100%), micro/macro precision, recall, F1 (excluding `NO_RELATION`), PR-AUC for rare labels, evidence-span F1, per-language F1, cross-language transfer, calibration (ECE/Brier), candidate-pair recall, **distant-evidence recall** (evidence or entity pair farther apart than the ±128 local radius), and exact consistency-violation rate. Report entity-recognition errors separately in end-to-end mode.

**Stress slices:** distant mention-pair evidence (including pairs beyond the ±128 window, where only the stage-6 → stage-11 relay path and `S1`/`S2` connect them); relations with >1 supporting sentence; multilingual coreference; negation; quantities/dates; code-switched input; long names in byte-fallback-heavy scripts; truncated context; high entity density; and syntactically similar positive/negative relation triggers.

**Distant two-hop correctness tests (before any relay ablation):** the §3.1.3 two-hop communication test (a source change outside `i`'s window at stage 6 reaches the relays after stage 6 and can reach `i` at stage 11; no same-stage long-distance source-to-source path) and the relay-persistence test (nonzero gradients from stage 11 to the stage-6 relay state and the relay initialization; stages 7–10 leave the relays unchanged) must pass on the implementation used for A15–A17.

**Controlled ablation table:**

| ID | Change from main candidate | Question |
|---|---|---|
| A0 | compact local-attention-only baseline, budget matched | does complexity help? |
| A1 | add three Lngrams only | does latent pattern memory drive RE gains? |
| A2 | replace wavelet stages with local attention at matched FLOPs | do wavelets add useful context transport? |
| A3 | replace GDN-2 with standard GDN or KDA | is erase/write channel selectivity worth it? |
| A4 | one vs two global document retrieval reads | is exact source access needed twice? |
| A5 | 3 SwiGLUs vs 6 narrower SwiGLUs, same parameter budget | is channel mixing underprovided? |
| A6 | single residual stream vs four-stream oHC | do hyperconnections earn their overhead? |
| A7 | categorical hard masking vs soft state feedback | does soft diffusion improve quality per step? |
| A8 | fixed progress vs confidence-asynchronous progress (historical; current policy is outcome-trained `RefinementDecider`, EXP-004-A3, §6.2.3) | does adaptive refinement help? |
| A9 | energy off vs energy on, with the mandatory hard rules always enabled (§7) | does the learned energy improve the precision/recall frontier? |
| A10 | 4 vs 6 vs 8 denoising steps, full runtime (current configs require exactly eight calls; the per-round strict F1 recorded in one validation pass gives the iteration curve, not separate trained policies) | does iteration pay off? |
| A11 | compact 256-bit Lngram discretizer vs paper-style 512-bit | does compact routing lose crucial capacity? |
| A12 | Lngram order `{2}` vs `{2,3}` | are 3-grams worth memory? |
| A13 | predicate-only masked annotation (provided entities) vs predicate + subject/object boundary pointers (EXP-004) | does boundary-pointer diffusion add value over label denoising alone? |
| A14 | oHC with reference quaternion routine vs a tested equivalent SO(4) implementation | same numerical behavior without changing model semantics? |
| A15 | `[local, local, local]` vs `[local, hybrid, hybrid]` attention stages (source-only local attention vs relay hybrid), equal train tokens, seeds and controlled compute | do the 16 relays help, especially on distant-evidence recall? |
| A16 | 8 vs 16 relay slots | is 16 the right relay count? |
| A17 | one hybrid encoder stage (6 or 11) vs two | is the two-hop route needed? |
| A18 | standard four-stream oHC vs optional eight-stream xHC with four active writes (relays use the same stream contract) | does the xHC branch earn its cost? |

A4 (one vs two denoiser retrieval layers) remains the ablation for `S1`/`S2`. A15–A18 are **experiments**, not permission to change the default silently; the default stays `[local, hybrid, hybrid]` with 16 relays, two hybrid stages, and four-stream oHC. For A15–A18 additionally record distant-evidence recall and calibration.

Run each comparison with identical training data, seeds (prefer ≥3), batch/token budget, maximum sequence length, and tokenization. Record wall-clock, peak device memory, parameter count, and token/relations per second. Report both *gold entity spans* and *predicted entity spans* so a detection bottleneck is not mistaken for failure of the relation denoiser.

**Success gates (to define before experiments):** insist on a meaningful **absolute** RE-F1 gain or better recall at the same precision, controlled cost increase, non-degrading multilingual tail languages, and lower contradiction rate. Avoid declaring a win from tiny differences without confidence intervals.

---

## 11. Implementation order / correctness tests

1. **Source immutability + annotation-mask tests** first: no generation head, no text-token remasking, copied source bytes identical after each diffusion step, predicted subject/object/evidence offsets in original source, no unseen surface strings.
2. **Tokenizer/offset tests** next: `encode/decode` consistency, Unicode coverage, normalization span mapping, all scripts, RTL, combining marks, and byte fallback.
3. **One-stream baseline** with simple local attention and a relation classifier; gold entity spans initially.
4. **15-stage encoder without diffusion**: verify each shape and residual-stream layout, including the relay sidecar `[B,16,4,512]`; compare gradient norms with and without oHC.
   - **Attention-stage tests (v1.3)**: run every §3.1.3 test — dense masked reference (forward + backward, padding) for stage 1 and for the hybrid stages, mask geometry (±128 window + 16 relays for source queries; all valid source + relays for relay queries; no relays at stage 1), single-softmax equivalence, separate source/relay projections per stage, two-hop communication, relay-gradient propagation from stage 11 to stage-6 relay state and relay initialization, relay pass-through at stages 7–10, oHC on both write-backs, no `[B,8,T,T]` allocation, no cross-document or padding influence.
5. **Lngram exact address tests**: round-trip packed symbols, no address aliasing for distinct codes in declared address space, correct prefix padding, optimizer updates to indexed rows, stable surrogate gradient, hash/code entropy across languages.
6. **Wavelet tests**: full-resolution band shapes, reconstruction `Σ B_j(V) ≈ V` (for chosen implementation), boundary behavior, finite gradients, measured receptive-field support, and sigmoid gate initialization.
7. **GDN-2 tests**: state-shape/direction correctness, independent reference scalar implementation vs chunked kernel, FP32/BF16 tolerance, reset at sample boundaries, forward/reverse alignment, channel-gate broadcast shapes.
8. **Two SPARSE GLOBAL ATTENTION layer tests** [22,23,24]: implement and run every §4.1.3 acceptance test, including full text-position addressability, `[B,8,M,T]` logical score tensor, independent early/final banks, cached bank reuse, and artificial distant needle/evidence retrieval. These are mandatory standalone denoiser layers, not implicit backbone attention.
9. **Diffusion tests**: no leaked gold labels during inference, `Z` remains normalized/nonnegative, partial-progress monotonicity where intended, computation within the fixed step limit, stop criteria, batch-equivalence with variable M.
10. **Constraint tests**: hard rules always obeyed on declared tractable components; known counterexamples/exceptions don't get wrongly excluded; solver fallback behavior is observable.
11. **End-to-end multilingual tests** on raw bytes with exact evidence spans and no hidden English-only tokenization assumptions.

Suggested code module boundaries:

```text
text/normalization_offsets
text/tokenizer_sentencepiece
text/multilingual_embedding
encoder/ohc_streams
encoder/local_attention
encoder/local_global_relay_attention
encoder/global_relay_streams
encoder/wavelet_dyn
encoder/lngram_single_table
encoder/gdn2_bidirectional
encoder/swiglu
encoder/backbone_15
entities/mention_pool
relations/candidate_pairs
relations/source_annotation_mask_overlay
relations/source_boundary_pointer_heads
relations/output_heads (boundary_pair_scorer, fact_output_decider, duplicate_fact_detector, same_entity_linker, refinement_decider)
relations/soft_state
relations/sparse_global_attention_1
relations/sparse_global_attention_2
relations/graph_mixer
relations/diffusion_scheduler
relations/energy_guidance
relations/factor_constraints
relations/evidence_head
train/losses
train/multilingual_sampling
eval/metrics_language_slices
```

---

## 12. Parameter, state and complexity budget

### 12.1 Grounded arithmetic for selected components

| Component | Representative weight count | Notes |
|---|---:|---|
| factorized vocabulary table + projection | **33.69M** | `131072*256 + 256*512` |
| three SwiGLUs | **4.72M** | `3 * 3*512*1024` |
| three 8-head local attention projections (source Q/K/V/O of stages 1, 6, 11) | **3.15M** | `3 * 4*512*512`, ignoring biases |
| two hybrid-stage relay Q/K/V/O projections (stages 6, 11) | **2.10M** | `2 * 4*512*512`, ignoring biases; separate from the source projections of the same stage |
| learned global relay initialization | **0.03M** | `16*4*512 = 32,768` (`learned_per_slot_four_stream`); optional relay type embeddings/biases additional |
| three WNet-Dyn projections/gates | **2.42M** | `3 * (3*512² + (5*8)*512)` |
| three Lngram lookup tables | **6.68M** | `[64*16²,8]` + `[64*16³,8]` per module |
| three Lngram discretizers | **0.39M** | `3*512*256`; readout projections additional |
| two dedicated sparse global-attention Q/K/V/O projections | **2.10M** | `2 * 4*512²`; bank projections included here; exact relation queries over all valid source tokens |
| 3 GDN-2 stages, oHC (including any relay-side controller parameters at stages 6 and 11), entity/graph/relation heads | **implementation-dependent** | directional projections, gates, quaternion controllers, ontology |

The *specified known subtotal* is about **55.28M** parameters (`55,275,520`: the v1.2 subtotal `53,145,600` plus `2,097,152` relay projections and `32,768` relay initialization) **before** Lngram readout projections, GDN-2 stages, hyperconnection controllers, entity heads, and graph/energy modules. The v1.2 planning envelope of 60–75M is **not** carried forward unchanged: the total for v1.3 is the output of the parameter-count script run on the implemented v1.3 model (with the two relay stages, their relay projections and relay initialization), recorded with the code version. Wider Lngram tables or an end-to-end NER head will change it.

The factorized tokenizer embedding accounts for the majority of parameters. To make the model substantially smaller, compare `V=64K` and `V=128K` while auditing byte-fallback/sequence inflation and rare-script accuracy; do **not** optimize parameters by silently harming languages.

### 12.2 Runtime

- Document encoder: `O(T*w*d + T*J*m_filter*d + T*H_delta*d_k*d_v + T*Lngram-lookup-cost + T*d*d_ff)` up to projection costs and implementation-specific constants, plus for each of the two hybrid stages `O((2*T*G + G²)*d)` relay attention work and `O(G*d²)` relay projections (`G=16`; score-count bound in §3.1.2); all are linear in `T` for fixed widths/windows/levels/relay count.
- Candidate-pair construction: potentially `O(n_entity²)` if all directed pairs considered.
- Relation denoiser per iteration: **two dedicated sparse global-attention** layers, each `O(M*T*d)` for exact relation-query to source attention, plus `O(M*degree*d)` for sparse graph interaction and Q/K/V/O projections. The query-side sparsity (`M` vs. `T`) is the cost reduction; there is no approximate source-key routing.
- Diffusion: `K_diff` multiplies **the denoiser cost**, not the document encoder cost.
- Soft guidance with gradients and exact factor decoding incur additional, potentially substantial cost; measure separately.

**No blanket “O(T)” statement** applies to the *entire end-to-end system* unless entity count and candidate-pair/constraint costs are controlled. Token-sequence mixing is linear-time in `T` under fixed settings, but pair enumeration and some graph solvers are not.

---

## 13. Configuration snapshot

v1.3: the `backbone` section merges the correction §5 YAML fragment (schedule, `local_attention`, `global_relay_attention`) with the unchanged v1.2 wavelet, Lngram, GDN-2 and SwiGLU settings; the `denoiser.sparse_global_attention` block carries the fragment's keys plus the remaining v1.2 keys; every other section is unchanged from v1.2.

```yaml
model: multilingual_diffusion_relation_extractor_v1_3_agent_locked
modality: text
input_mode: immutable_already_existing_utf8_text
output_mode: source_anchored_annotation_pointers_not_generated_text
learned_output_policy: learned_output_heads_v3  # EXP-004-A3 (§6.2.3); strict native load, explicit verified v2 import only
agent_contract:
  enforce_reference_matrix: true
  forbid_undocumented_substitutions: true
  forbid_text_decoder: true
  forbid_vocab_logits: true
  forbid_mutating_source_ids: true
  require_explicit_revision_for_architecture_changes: true
language_scope: universal_utf8_input_with_unequal_expected_accuracy

text:
  tokenizer: sentencepiece_unigram_byte_fallback
  vocab_size: 131072
  normalize: NFC_with_raw_utf8_offset_map
  byte_fallback: true
  sentencepiece_normalization_rule_name: identity
  sentencepiece_remove_extra_whitespaces: false
  sentencepiece_add_dummy_prefix: false
  max_tokens: 4096
  recommended_training_tokens: [512, 1024, 2048]
  embedding_dim: 256
  hidden_dim: 512
  document_chunking: overlap_with_span_reconciliation

backbone:
  computational_stages: 15
  schedule:
    - local
    - wavelet
    - lngram
    - gdn2_bidir
    - swiglu
    - local_global_relay_sparse  # stage 6
    - wavelet
    - lngram
    - gdn2_bidir
    - swiglu
    - local_global_relay_sparse  # stage 11
    - wavelet
    - lngram
    - gdn2_bidir
    - swiglu
  residual_streams: 4
  hyperconnections: oHC_SO4
  xhc_8_stream_4_active_experiment: false
  rmsnorm: true
  local_attention:
    heads: 8
    head_dim: 64
    radius_each_side: 128
    pure_local_stages: [1]
    hybrid_local_global_stages: [6, 11]
  global_relay_attention:
    enabled: true
    learned_relay_slots: 16
    state_shape: [B, 16, 4, 512]
    heads: 8          # global_relay_heads
    head_dim: 64      # global_relay_head_dim
    initialization: learned_per_slot_four_stream
    persist_relay_state_between_hybrid_stages: true
    relay_update_stages: [6, 11]
    relay_other_stages: identity_passthrough
    bidirectional_source_relay_edges: true
    source_to_source_outside_window: false
    global_reads_all_valid_source_tokens: true
    source_queries_read_all_relays: true
    include_relay_to_relay_attention: true
    combined_local_global_softmax: true
    separate_source_and_relay_qkvo_projections: true
    noncausal: true
    allow_global_relays_as_source_pointers: false
    allow_full_TxT_attention_matrix: false
  wavelet: {levels: 4, bands: 5, gate_groups: 8, gates: sigmoid,
            filter_family: db10, filter_taps: 20, transform: undecimated}
  lngram:
    modules: 3
    orders: [2, 3]
    discretizer_bits: 256
    bits_per_route: 4
    routes: 64
    symbol_alphabet: 16
    vector_dim_per_table_row: 8
    tables_per_order_per_module: 1
    training_gradient: surrogate
  gdn2:
    bidirectional: true
    heads_per_direction: 4
    key_dim: 32
    value_dim: 64
    channel_decay: true
    channel_erase: true
    channel_write: true
  swiglu: {count: 3, intermediate_dim: 1024}

denoiser:
  diffusion_domain: masked_source_anchored_annotation_fields
  immutable_source_text: true
  mask_input_subword_ids: false
  sample_vocabulary_text_tokens: false
  annotation_fields: [subject_start, subject_end, ontology_relation_label, object_start, object_end, evidence_span]
  baseline_masked_fields: [ontology_relation_label, evidence_span]  # provided entities: boundary fields observed; source-boundary mode masks all six
  pointer_candidates: any_source_byte_boundary  # EXP-004 (user approved 2026-10-18); v1.3: existing_source_span_bank_only
  pointer_heads: [subject_start, subject_end, object_start, object_end]  # every source token + NONE; end conditioned on start
  pointer_byte_boundary_head: true  # raw UTF-8 boundary inside the chosen piece
  source_queries: {minimum: 64, density_numerator: 10, density_denominator: 29}  # count = max(64, ceil(T*10/29)), no upper cap; measured, PLAN EXP-004
  max_refinement_steps: 8  # EXP-004-A3: config validation requires exactly 8
  refinement_steps: 8  # every real slot executes all eight calls in training, extraction and validation
  relation_label_count: 64  # includes NO_RELATION, configurable
  sparse_global_attention:
    mandatory: true
    architecture: exact_relation_query_to_all_source_cross_attention  # v1.3 fragment name; v1.2: asymmetric_relation_query_global_cross_attention (same operation)
    layers: 2
    placement: relation_denoiser_every_diffusion_iteration
    heads: 8
    head_dim: 64
    query_count: candidate_relation_slots_M
    keys: all_valid_source_tokens_T  # original source positions only; never the 16 encoder relays
    noncausal: true
    layer_1: {name: SparseGlobalAttention1, source_bank: stage_5_early}
    layer_2: {name: SparseGlobalAttention2, source_bank: stage_15_final}
    separate_projections: true
    source_key_top_k: null  # exact all-position scores; not approximate retrieval
    update_document_tokens: false
    allow_TxT_attention_matrix: false
  global_reads: 2  # compatibility alias for mandatory sparse-global layers
  cache_early_bank_at_stage: 5
  cache_final_bank_at_stage: 15
  graph_neighbor_limit_initial: 16
  soft_state: {uses_probabilities: true, uses_mask_visibility: true,
               initially_revisable: true}
  energy_guidance: disabled_for_baseline
  exact_constraints: mandatory_hard_rules_always_on  # §7 decision; not switchable

train:
  data_modes: [provided_entity_spans, optional_joint_ner]
  languages: balanced_by_language_or_script
  precision: bf16_plus_fp32_sensitive_ops
  optimizer: AdamW
  evaluate_true_class_prior: true
  crosslingual_and_tail_language_reporting: true
```

---

## 14. References and implementation sources

All URLs were checked in the design review. References establish the named **individual components**, not the combined model's performance.

1. **SentencePiece training options** — `--model_type=unigram`, character coverage and `--byte_fallback`: https://google.github.io/sentencepiece/doc/options/
2. **SentencePiece special symbols / unknown-character avoidance**: https://google.github.io/sentencepiece/doc/special_symbols/
3. **oHC: Orthogonal Hyper-Connections on SO(4) via Quaternions** (Guo et al., 2026): https://arxiv.org/abs/2609.02672
4. **xHC: Expanded Hyper-Connections** (2026): https://arxiv.org/abs/2607.14530
5. **WNet: Discrete Wavelets Transform for Efficient Token Mixing** (Salama et al., 2026), especially WNet-Dyn sigmoid gates and undecimated filters: https://arxiv.org/abs/2610.04720
6. **Lngram: N-gram Conditional Memory in Latent Space** (Zheng et al., 2026): https://arxiv.org/abs/2605.24869
7. **Lngram official implementation and single-table reproduction advice**: https://github.com/zyaaa-ux/Lngram
8. **Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention** (Hatamizadeh, Choi & Kautz, 2026), eqs. (8)–(12): https://arxiv.org/html/2605.22791 ; official code: https://github.com/NVlabs/GatedDeltaNet-2
9. **Soft-Masked Diffusion Language Models** (Hersche et al., ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac6bd5acdf0c9446389e56e919f62ff0-Abstract-Conference.html
10. **Masked Diffusion Decoding as x-Prediction Flow** (Wang et al., 2026): https://arxiv.org/abs/2606.29066
11. **Energy-Based Diffusion Language Models for Text Generation** (Xu et al., ICLR 2025): https://proceedings.iclr.cc/paper_files/paper/2025/hash/535baca36883a4e0450423b26b150a48-Abstract-Conference.html
12. **Constraints Are Graphs, Not Chains: Exact Decoding for Diffusion Language Models / FactorDLM** (Su & Zhang, 2026): https://arxiv.org/abs/2609.32900
13. **MultiTACRED: A Multilingual Version of the TAC Relation Extraction Dataset** (Hennig, Thomas & Möller, ACL 2023): https://aclanthology.org/2023.acl-long.210/ ; corpus access is license-controlled: https://catalog.ldc.upenn.edu/LDC2024T09
14. **TPLinker: Single-stage Joint Extraction of Entities and Relations Through Token Pair Linking** (Wang et al., EMNLP 2020), source-anchored span/entity links, *not diffusion*: https://arxiv.org/abs/2010.13415
15. **SentencePiece Python offset/byte-fallback semantics** (official source): https://github.com/google/sentencepiece/blob/master/python/README.md — review the zero-width intermediate-byte-piece offset convention.
16. **SentencePiece normalization documentation** (official): https://google.github.io/sentencepiece/doc/normalization/ — `identity`, whitespace flags, raw-versus-normalized text.
17. **WNet full methods, §4.1–4.2, Eqs. (6–7)**: https://arxiv.org/html/2610.04720v1
18. **Lngram full methods, §2.2–2.5 and Appendix A**: https://arxiv.org/html/2605.24869v1
19. **Gated DeltaNet-2 full methods, §3.1 Eqs. (8–12)**: https://arxiv.org/html/2605.22791v1
20. **oHC full methods, §3.6, §5 and quaternion appendix**: https://arxiv.org/html/2609.02672v1
21. **xHC project / alternative branch**: https://arxiv.org/abs/2607.14530 — never substitute without an explicit ablation.
22. **Longformer: The Long-Document Transformer** (Beltagy, Peters & Cohan, 2020), global-local attention inspiration: https://arxiv.org/abs/2004.05150 — our *asymmetric relation-query cross-attention* is an adaptation, not an exact Longformer reimplementation.
23. **ETC: Encoding Long and Structured Inputs in Transformers** (Ainslie et al., EMNLP 2020), dedicated global-local attention roles: https://aclanthology.org/2020.emnlp-main.19/ — architectural inspiration, not a reproduction of its global/local encoder.
24. **Hugging Face Longformer attention implementation** (reference for separate global Q/K/V handling and masking): https://github.com/huggingface/transformers/blob/main/src/transformers/models/longformer/modeling_longformer.py — reference only: original global-attention update is symmetric, while our relation-to-source read is deliberately one-way.
25. **Big Bird: Transformers for Longer Sequences** (Zaheer et al., 2020): https://arxiv.org/abs/2007.14062 — **contextual comparison only**: random + local + global sparsity and the distinction between added global tokens and designated source globals. Do **not** implement its random attention blocks, learned token top-k, k-means retrieval, hash routing, or a new block-sparse pattern without a separate architecture revision.

**v1.3 encoder relays [22–25]:** [22] supplies local window attention plus a fixed-size global set (linear-in-length score work); [23] supplies an added global-token bank with global-local attention and distinct global/source roles; [24] is the masked local/global semantics and separate-projection reference, used to check correctness against dense masked attention (its source-token global-mask API is **not** copied: our globals are added relays). Our learned 16-relay sidecar, active only at encoder stages 6 and 11 with four-stream oHC storage and a two-hop route, is a **proposed variant**, not a reproduction of any cited architecture; no source states that the integrated RE architecture is a validated published model.

### Final interpretation

The model operates only on source-anchored annotation masks; it never generates new text. The model intentionally spends its 15 document-encoder stages on **distinct sequence, memory and channel-mixing operations**; stages 6 and 11 add 16 learned global relays that carry compressed document-wide context between distant source positions in two hops, without `T×T` attention. The two **mandatory sparse global-attention layers** (S1/S2, §4.1) run only on relation slots, attending to all original-document positions through cached early/final key/value banks. This lets them revisit exact source positions at each soft denoising iteration without rerunning the encoder. The three Lngrams remain central to the RE design, while oHC maintains four residual streams. Universal UTF-8 *input coverage* comes from byte-fallback tokenization and offset-safe Unicode handling; multilingual *extraction accuracy* must be earned and measured. Energy guidance and exact graph constraints are optional, explicitly costly additions whose benefit must be demonstrated after the baseline works. Report every outcome, including the relay design, as experimental until trained and ablated.


---

## 15. Agent handoff and stop conditions (normative)

### 15.1 Reference-locked implementation sequence

Implement in this order, checking the cited source **before** coding each component and putting a link to its formula/implementation in the module documentation:

1. **Source/annotation semantics** [14,15,16]: immutable raw bytes and token IDs, span-to-byte alignment, annotation overlay, fixed source pointers. Before any neural model, test the example `Alice founded Acme.` with masked subject/predicate/object/evidence fields and exact substring reconstruction.
2. **Tokenizer** [1,2,15,16]: train or load SentencePiece **Unigram** with byte fallback and identity internal normalization. Verify all declared flags and detect whitespace collapse/offset drift. Save the exact `.model` artifact and vocab checksum.
3. **15-stage backbone wiring** (this spec, §2): construct exactly `[L,W,N,D,F,H,W,N,D,F,H,W,N,D,F]` (`L` = local-only attention, `H` = hybrid local + global-relay attention). Assert three and only three Lngram modules, three SwiGLUs, 4-stream oHC, the `[B,16,4,512]` relay sidecar, and `d=512` everywhere.
   - **Attention stages** [22,23,24], detailed in §3.1: stage 1 local-only; stages 6 and 11 hybrid with 16 learned relays, one softmax per query, separate source/relay projections, synchronous source/relay updates, relay pass-through elsewhere. First build the dense masked reference for short sequences, then the production windowed kernel with relay keys; compare forward and backward with padding before optimizing.
4. **oHC** [3,20]: reproduce quaternion-pair `SO(4)` residual mixing and test gradients, orthogonality and determinant. Our read/write equation is an adaptation; annotate deviations with mathematical rationale.
5. **Wavelet** [5,17]: implement full-resolution à trous decomposition, five bands, sigmoid scale selection, multiplicative value branch; compare to Eqs. (6–7) and explicitly test boundary conditions.
6. **Lngram** [6,7,18]: reproduce discrete route-address packing, exact order-2/3 lookup, context-aware readout and authors' counterfactual-gradient idea; our compact table dimensions are fixed §3.3. Test nonzero effective route-projection learning.
7. **GDN-2** [8,19]: first test a scalar per-token reference implementation of Eqs. (8–12), then parallel/chunked kernel. Only after equivalence is established add a reverse-direction scan.
8. **Two mandatory SPARSE GLOBAL ATTENTION layers** [22,23,24], detailed in §4.1: implement `SparseGlobalAttention1` and `SparseGlobalAttention2` as independent, asymmetric relation-query-to-all-source cross-attention modules from the cached early/final banks. Execute **both** at **every** annotation diffusion step. Their keys are original source positions only, never the encoder relays. Do not introduce a search index, cluster selector, approximate key sampling, or a full Longformer document self-attention layer into the baseline.
9. **Masked annotation diffusion** [9,10,14]: develop a **no-language-generation** denoiser predicting ontology labels, pointers to existing spans, and optional source evidence boundaries. Condition on current annotation masks and soft predictions; evaluate revisability.
10. **Graph guidance** [11,12]: start with no guidance, add learned energies after baseline, then validated local hard factors. Implement a clear failure/fallback path for intractable exact factor graphs.

### 15.2 Required CI assertions

```text
assert tokenizer.algorithm == "unigram"
assert tokenizer.byte_fallback is True
assert tokenizer.internal_normalization == "identity"
assert source_bytes_after == source_bytes_before
assert source_token_ids_after == source_token_ids_before
assert model.has_vocabulary_generation_head is False
assert model.backbone_stage_count == 15
assert model.stage_schedule == ["L","W","N","D","F","H","W","N","D","F","H","W","N","D","F"]
assert backbone.stage_names[0] == "local"
assert backbone.stage_names[5] == "local_global_relay_sparse"
assert backbone.stage_names[10] == "local_global_relay_sparse"
assert backbone.pure_local_stages == [1] and backbone.hybrid_local_global_stages == [6, 11]
assert count_modules("Lngram") == 3
assert count_modules("SwiGLU") == 3
assert residual_streams == 4
assert encoder.global_relay_count == 16
assert encoder.relay_stream_shape[-3:] == (16, 4, 512)
assert encoder.relay_heads == 8 and encoder.relay_head_dim == 64
assert source_local_radius == 128
assert hybrid_stage_source_masks_are_window_plus_all_relays()   # stage 1: window only, no relays
assert hybrid_stage_relay_masks_are_all_valid_source_plus_relays()
assert padding_and_other_documents_do_not_influence_source_or_relay_states()
assert hybrid_attention_uses_one_softmax_per_query()
assert hybrid_stages_have_separate_source_and_relay_qkvo() and stage_6_params_independent_of_stage_11()
assert relays_pass_through_unchanged_at_non_hybrid_stages()
assert relay_gradients_reach_stage_6_relay_state_and_relay_init_from_stage_11()
assert encoder_production_does_not_materialize_T_by_T()
assert relay_slots_are_not_entity_or_evidence_candidates()
assert all_quaternion_matrices_orthogonal()
assert gdn2.has_channel_decay_and_separate_erase_write()
assert wavelet.transform == "undecimated"
assert wavelet.scale_gate_activation == "sigmoid"
assert denoiser.global_relation_to_source_reads == 2
assert denoiser.sparse_global_attention_layers == ["SparseGlobalAttention1", "SparseGlobalAttention2"]
assert denoiser.S1.source_bank_stage == 5
assert denoiser.S2.source_bank_stage == 15
assert denoiser.global_keys_are_original_source_positions()   # never the 16 encoder relays
assert all(s.query_len == M and s.kv_len == T for s in denoiser.sparse_global_attention_layers)
assert all(s.heads == 8 and s.head_dim == 64 for s in denoiser.sparse_global_attention_layers)
assert no_source_key_sampling_or_pooling_in_baseline()
assert no_source_T_by_T_global_attention_scores()
assert denoiser.vocab_logits is None
assert all_annotation_offsets_refer_to_original_utf8_source()
assert every_generated_surface_string_is_disabled()
assert denoiser.training_noise_changes_only_annotation_fields()
```

These are **design-level assertions**; translate them to framework-specific integration/unit tests. When a reference does not implement one of our RE adaptations (e.g. bidirectionality), test the published forward algorithm independently, then test the adaptation.

### 15.3 Mandatory design deviation log

If an implementation agent proposes changing any of the following, **do not make the change in the baseline**: tokenizer algorithm/size, 15-stage order (including the local-only stage 1 and hybrid stages 6 and 11), count of Lngrams/SwiGLUs, 4-stream oHC, the 16 learned global relays and their two-way single-softmax attention pattern, the ±128 local radius, two mandatory sparse global-attention layers, immutable-text extraction semantics, GDN-2 gate rule, wavelet sigmoid gate, or relation-annotation diffusion. If the hybrid relay attention cannot be implemented as described, report the obstruction; do not substitute a different sparse-attention algorithm. Instead produce a separate proposal containing:

```yaml
deviation_id: EXP-000
baseline_component: ...
original_reference: ...
exact_proposed_change: ...
reason_published_algorithm_cannot_be_used: ...
shape_and_parameter_delta: ...
correctness_tests: ...
controlled_quality_and_cost_ablation: ...
status: PROPOSED_NOT_IMPLEMENTED
```

An agent may implement such a variant **only after explicit approval**, behind a configuration flag, with the reference implementation retained for comparison. Record the arXiv version, repository URL, immutable Git commit SHA (if a code release exists), and any local reference-kernel hash in an implementation manifest; floating `main` is not a reproducibility target. **Do not optimize away a component on the basis of intuition or aesthetic symmetry.** The initial job is to implement, verify and measure the specified architecture—not to redesign it.
