# Source-byte coordinates and learned output heads

Native A5 uses the [joint circuit](joint_circuit.md) for relation/token likelihood
and [learned actions](a5_mentions_first.md) for ten-call refinement. This reference
specifies grounding and shared learned heads, not an alternate refinement driver.

## Documents, tokens and bytes

A source-pointer context records each packed document's original UTF-8, token
covers and packed token range. The token domain is every own-document source
position plus NONE at physical index T; other documents/padding are masked. The
conditional byte domain covers every UTF-8 character boundary inside the chosen
raw token cover, with no width truncation. NONE has byte0. Byte-fallback pieces
may have empty covers; coherent alternatives retain exact token/byte provenance.

Offsets are half-open raw-byte ranges. Invalid/reversed/cross-document spans are
rejected, never snapped, clamped, repaired or resampled. Relays/NFC views are not
pointer targets. Supplied spans keep their raw endpoints; generated surfaces do
not exist. Every emitted span belongs to the referenced entity group's mentions.
Native proposed evaluation matches the selected raw alias, not an alias union.

## Pointer queries

Four token heads score SS/SE/OS/OE against full own-document source plus NONE.
End queries include the soft start embedding, avoiding a T-by-T span matrix.
Conditional byte logits combine the selected token feature, query and sinusoidal
byte-offset features. Gold-token byte training is independent of token argmax.
Real illegal positions have negative-infinity token logits; padded query rows
have exactly zero token/byte outputs.

Source query count is `max(64,ceil(10*T/29))`, using exact integer ceiling and
actual document length, not padded length. The10/29 density is training-derived
99.9th percentile; no validation-fitted upper limit or fixed query embedding table
is introduced. Query features use a common learned vector and logical-slot
sin/cos features. Supplied/gold banks instead share learned alias choice and pair
calls from zero, preserving supplied IDs without using them as policy features.

Token/relation loss is exact conditional full/partial-event joint likelihood,
not independent raw-token CE. Conditional bytes/evidence and known-only mention/
boundary auxiliaries retain their masks and reductions. Generated commitments
never become gold evidence. Unknown, observed and padded fields are distinct.

## Boundary scoring

For each unobserved role, take the top8 start/end source tokens, yielding64
candidate intervals plus NONE. Conditional byte argmax supplies raw endpoints;
invalid spans are masked and NONE stays legal. Features have width `4H+37`:
query, endpoint and strict-interior source vectors; width embedding32; start/end
log probabilities; byte probabilities; and a NONE flag. Empty strict interiors
are exactly zero. Selected-span pooling uses raw-cover overlap, excluding a
previous piece ending at the start and including empty byte pieces inside it.

The scorer has two width512 GELU/LayerNorm/dropout0.1 layers, one4-head
candidate-attention layer, then a score projection. Query-role tiles have128
rows; dummy rows allow only NONE and are removed. Candidate attention masks are
materialized at their full logical shape before backend attention.

Marginal CE is `-log(sum p(option))` over all candidate representations of the
known raw gold span; missing/unknown candidates supply no target. Supplied roles
skip candidate generation and the neural scorer, using fixed one-hot features
with source pooling still attached. Known roles retain score-network gradients;
prediction-only roles preserve dropout draws/features without score-network
gradients. A prediction-only first call must not freeze later supervised state.

## Fact, Duplicate and entity linking

Shared binary networks have two width512 Linear→GELU→LayerNorm→Dropout0.1
layers and a scalar projection. Flat global rows run in4096-row tiles with
execution padding removed before losses. Unknown target rows are selected out
before neural work; an all-unknown head has graph-free zero loss and no optimizer
update. Fact consumes detached inputs; Duplicate query/source and supervised
boundary query/source paths retain their specified gradients.

Fact uses the final query, native relation distribution, local energy, exact
selected-label identity/posterior and boundary/entropy/geometry features. Its
current first weight is `[H+3R+27,512]`. The27 scalar features include four
incident energy channels: edge, antisymmetry, exclusion and cardinality. There
is no soft-type energy input. BCE plus soft-F1 trains known validity; the raw
sigmoid is `fact_probability`, never calibrated relation confidence.

Duplicate features use query/subject/object vectors and relation probabilities,
symmetric pair combinations and geometry. Only within-document pairs are built;
unknown matches never become negatives. Native grouping uses relation-compatible
learned admission and learned representative utility, not unrestricted pairwise
transitive closure or maximum Fact probability. Retained committed assertions
participate during the document's executed training window. Empty assertions
remain zero-row, with no placeholder fact or zero-sized broadcast.

Same-entity linking scores symmetric mention-pair features: endpoint/interior
vectors, exact/folded text equality, folded character3-gram Jaccard, acronym and
token-gap features, plus optional type probabilities. Full Unicode case folding
is a feature only, never a merge rule. Known same/different entity targets train
links; unknown identities stay unknown. Sigmoid≥0.5 links form connected
components without changing any source span. Component admission and alias choice
then use their learned utilities rather than byte order or retained provenance.

## Confidence and exact constraints

Use the selected label's last-executed circuit conditional given selected token
endpoints, excluding its own R commitment. A committed NO_RELATION emits no fact.
Mandatory frozen ontology projection may keep/reject the exact positive predicate,
never replace it. Fact and representative inputs include that predicate's identity
and posterior independently of argmax. Relation temperature fits are diagnostics;
Fact JSON has `calibration_status: uncalibrated_fact_head` and no `confidence`.
See [calibration](calibration.md) and [guidance](guidance.md).

## Padding, pooling and numerical requirements

Interleaved endpoint gathers preserve directed order and repeated-index gradients.
Mention pooling tiles64 mentions over source scores computed once; empty rows
skip projection. Physical query/byte axes use checked power-of-two buckets but
never truncate real support. Cached source/byte contexts retain original document
coordinates across formation/pair windows; no fixed two-chain schedule replaces
learned actions.

Select padding/unused positions before arithmetic or prefix sums. Nonfinite real
used inputs remain errors; `NaN*0` is not isolation. Strict-interior means exclude
endpoints and unrelated tokens. Entropy uses exact `-p*log(p)` for positive mass,
selects exact-zero entries out before log and retains invalid-mass errors. Observed
features are fixed constants, not learned confidence.

Retain independent f64 full-source factorization/VJP, byte-boundary reachability,
UTF-8/NFC/fallback grounding, top8 candidate/order/mask, coherent union-event CE,
zero-interior, unknown-row, dirty-padding, selected-label, empty-group, repeated-
gather and known/prediction dropout replay assertions. Compare actual input and
parameter gradients, not only outputs. Packed documents and padded roles must
have exact zero cross-gradients. These requirements do not establish quality,
throughput or a cause for any particular production failure.
