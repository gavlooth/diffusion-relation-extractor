# H030-reviewer-training-error

Evaluation only: all source labels and reviewer verdicts here are measurement data, never training input. GPU use, model inference, production pause and service action: zero.

Here “false rejection” means **disagreement with a source-labelled positive**, not proven reviewer error. A label can be wrong, weakly grounded or use an adjectival/generic endpoint. These controls are labelled TRAIN facts, not a sample of true unlabelled model emissions; accuracy does not transfer automatically between those populations.

## Concrete reviewer defects identified in parent inspection

**Do not feed this reviewer's current unsupported verdicts into production, and do not run the proposed three-hour paired test as-is. Fix the reviewer criteria before acquisition or expensive training.** This is a response to concrete failures below, not a new numerical cutoff. All H030 artifacts stay evaluation-only; computed verdicts and original reviewer answers are unchanged.

- **Example 12, SREDFM/de, document `5117096`: invented contrary evidence.** The supplied opening explicitly says `Erich Martin Hering … † 18. August 1967 in Berlin`. The fact is `Erich Martin Hering → place of death → Berlin`, object bytes `[112,118]`. The reviewer nevertheless wrote: “The document states that Hering died in Groningen; Berlin is mentioned as his workplace, not his death place.” Groningen is not in the supplied document. Berlin's later workplace mention does not cancel the explicit death statement.
- **Example 17, REDFM/es, document `71314-1`: ignored supporting border evidence.** The full document has two sentences: `El río Brahmaputra le sirve de frontera norte con el estado de Assam. Meghalaya formaba parte de Assam hasta que el 21 de enero de 1972 se convirtió en un estado independiente.` The fact is `Assam → shares border with → Meghalaya`, bytes `[64,69] → [71,80]`. Resolving `le` to Meghalaya supports the shared border; the supplied definition explicitly allows a border “either by land or water.” The reviewer's categorical “does not state” reason ignores that first sentence. If the clipped anaphor were genuinely unclear, the current procedure already permits uncertain; that is different from asserting no border evidence.
- **Examples 7, 11, 14 and 18: task-incompatible rejection of country mentions solely for adjectival form.** The released annotations below identify these exact spans as country entities and label the selected relations positive. The reviewer's reason in every case is that an adjective is not a country entity. That morphological veto is not part of this task. This does not establish that every nationality adjective proves citizenship, or that every source label is correct; it does establish that legal mention form cannot itself be a rejection reason.

| Example / document | Supplied text and selected fact | Released object annotation |
|---|---|---|
| 7 / `6372534` | `programma televisivo statunitense`; `Young Person's Guide to History → country of origin → statunitense` | `[59,71]`, `LOC`, `source_id: Q30`, positive `P495` |
| 11 / `314924` | `ήταν Γάλλος δρομέας`; `Αλέν Μιμούν → country of citizenship → Γάλλος` | `[105,117]`, `LOC`, `source_id: Q142`, positive `P27` |
| 14 / `6440170` | `footballeur international grec`; `Dimítrios Diamantákos → country of citizenship → grec` | `[82,86]`, `LOC`, `source_id: Q41`, positive `P27` |
| 18 / `1958893` | `białoruski piłkarz`; `Michaił Litwinczuk → country of citizenship → białoruski` | `[124,135]`, `LOC`, `source_id: Q184`, positive `P27` |

The supplied `country of origin` definition concerns a work/product's origin; `country of citizenship` concerns a country recognizing a person as its citizen. Example7's opening directly describes the program's national origin. For examples11/14/18, whether a nationality description establishes citizenship under the native annotation convention is a separate semantic question, not settled merely by the released positive or country URI. The concrete defect established here is the blanket morphological veto, not an independently adjudicated citizenship verdict. Keep the source positives unchanged.

Read-only code evidence at production revision `e5afc725`: `src/data/mod.rs:99-103,115-135` preserves native mention spans, types, entity IDs and relation endpoints; `src/eval/modes.rs:257-263` resolves exact source-byte mentions without a noun/adjective filter; `src/train/production_head_targets.rs:13-19,58-87` maps unambiguous exact mentions to their native relation target; `src/data/mod.rs:69-82` treats the matching positive relation as true. The four spans above match their recorded country entities, rather than being malformed invented endpoints.

These are **parent-inspection findings plus read-only annotation/code inspection**, not independent human adjudication, a random error audit or an additional reviewer pass. Do not divide these six selected cases by a population denominator to estimate error. They demonstrate concrete failure modes that the conditional source signatures do not excuse. The separate [cheapest corrective proposal](../plans/reviewer-correction-proposal.md) changes no H030 verdict and authorizes no new paid review.

## Sampling and meaning of the decisions

Seed `H030-reviewer-training-error-v1`; 30 labelled-right facts per available source/language, each from a different document text: 720 positives plus 30 KLUE negative pairs. Documents are hash-random sampled before one annotated relation and one mention per endpoint are independently hash-chosen. This is document-balanced, not uniform over all relation mentions. H029’s unchanged wrapper shows the same full document, exact spans, native relation name and definition, hiding source, split and source label. One reviewer pass per fact; only the historical format-only recovery rule may repeat a request.

Cell intervals are marginal two-sided 95% Wilson binomial intervals. Source acceptance and false rejection use equal-language Wilson MOVER, matching the planned equal candidate quotas per available training language. No simultaneous Bonferroni intervals are used. Source contamination transforms each language before pooling: c ≤ Σ(w·s_l·(1−q_l)/q_l)/Σ(w·u_l), capping each numerator contribution by u_l. Approximate MOVER uses the transformed Wilson limits. H029 rates are fixed conditional scenarios, not known population truth; these intervals omit H029 sampling uncertainty, reviewer systematic error, checkpoint drift and transfer error.

The numerical signatures are conditional H029-point hypotheses, NOT owner-set training-approval gates. For one language the signature compares q with 1/(1+u); source signatures compare stratified c with S=Σw·s_l. Before registration, parent engineering direction clarified that noisy eight-item H029 support estimates, including zero, must not categorically exclude languages. A zero-support scenario is uninformative about contamination, not safe and not automatically unfit. Actual training approval requires a later risk/cost decision from this evidence. No source or language is approved for training here, and a conditional KILLED verdict is not a categorical language ban.

The assumption is that the reviewer is as accurate on unlabelled true emitted facts as on these labelled facts within each language. Source labels can themselves be wrong. H029 is validation data from older checkpoint5904; neither those labels nor this measurement may enter training. q counts supported only; false rejection counts unsupported only. Uncertain and missing votes never become training labels.

## Per-source measurements

| Source | Right S/U/?/missing | False rejection (95%) | Acceptance q (95%) | Known-negative acceptance (95%) | Conditional signature |
|---|---|---|---|---|---|
| klue | 19/11/0/0 | 36.7% [21.9%, 54.5%] | 63.3% [45.5%, 78.1%] | 2/30 = 6.7% [1.8%, 21.3%] | KILLED (acceptance only; contamination unavailable) |
| redfm | 99/50/1/0 | 33.3% [27.1%, 41.3%] | 66.0% [58.1%, 72.3%] | none available | SURVIVES |
| sredfm | 397/132/11/0 | 24.4% [21.7%, 28.6%] | 73.5% [69.4%, 76.4%] | none available | SURVIVES |

All available training languages receive equal source weights: KLUE1, REDFM5, SREDFM18. REDFM ar/zh have no prepared TRAIN shards and are not replaced with validation/test. These source weights match planned candidate draws; H029’s original emission-volume weighting is also shown below.

## Stratified source contamination scenarios

| Source | H029 equal-language S / u | Contamination upper estimate (conditional 95%) | c − S (conditional 95%) | Computed verdict |
|---|---|---|---|---|
| redfm | 8.4% / 88.6% | 4.6% [3.1%, 7.6%] | -3.8% [-5.2%, -0.8%] | SURVIVES |
| sredfm | 8.0% / 90.4% | 3.4% [2.6%, 4.9%] | -4.7% [-5.4%, -3.1%] | SURVIVES |

These are not measured contamination or full 95% contamination guarantees. Zero H029 support cells contribute zero only in the fixed observed-point scenario; their true support can be nonzero. Source verdicts are separate and do not rescue one another.

REDFM's conditional upper estimate is 4.56% [3.15%, 7.56%], below its fixed equal-language H029 supported share 8.39%; its difference interval is entirely negative, so the registered signature SURVIVES. SREDFM likewise gives 3.36% [2.64%, 4.92%] versus 8.04%, and SURVIVES. KLUE's acceptance interval [45.5%, 78.1%] crosses the numerical 50% comparison, so that hypothesis is KILLED; its zero observed H029 support cannot identify contamination.

The single-language conditional signatures are KILLED for KLUE/ko; REDFM/de,en,es,fr; and SREDFM/es,it,ko,pt,zh. Their intervals do not clear the registered numerical comparisons. These are risk signals, **not proven reviewer unfitness or automatic exclusions**. No source or language is approved for training; parent review of the evidence and the Part 2 plan remains necessary.

## Requested scalar contamination expression

| Source | Original H029 supported / unsupported share | Requested estimate / lower-q substitution | Uncertain-corrected estimate / lower-q substitution |
|---|---|---|---|
| klue | 0.0% / 100.0% | unavailable / unavailable | unavailable / unavailable |
| redfm | 6.0% / 91.8% | 3.3% / 4.6% | 3.4% / 4.8% |
| sredfm | 7.9% / 90.5% | 3.1% / 3.8% | 3.2% / 3.9% |

Requested: c ≤ s(1−q)/(q(1−s)). Since only unsupported votes train, excluding H029 uncertain mass gives c ≤ s(1−q)/(q·u). The table uses original H029 source s/u with pooled q, so it is a homogeneous-acceptance scenario only, not a generally valid source bound; the stratified expression is used above. Lower-q substitutions are not joint 95% contamination limits. Zero support or zero q leaves usable contamination evidence unavailable, never zero by assertion.

## Per-language measurements

| Source/language | Right S/U/?/missing | False rejection (95%) | Acceptance q (95%) | Conditional q comparison | Verdict | H029 zero-support limitation |
|---|---|---|---|---|---|---|
| klue/ko | 19/11/0/0 | 36.7% [21.9%, 54.5%] | 63.3% [45.5%, 78.1%] | 50.0% | KILLED | contamination unestablished; not an exclusion rule |
| redfm/de | 18/11/1/0 | 36.7% [21.9%, 54.5%] | 60.0% [42.3%, 75.4%] | 50.0% | KILLED | contamination unestablished; not an exclusion rule |
| redfm/en | 22/8/0/0 | 26.7% [14.2%, 44.4%] | 73.3% [55.6%, 85.8%] | 60.6% | KILLED | nonzero observed support |
| redfm/es | 17/13/0/0 | 43.3% [27.4%, 60.8%] | 56.7% [39.2%, 72.6%] | 52.8% | KILLED | nonzero observed support |
| redfm/fr | 21/9/0/0 | 30.0% [16.7%, 47.9%] | 70.0% [52.1%, 83.3%] | 53.0% | KILLED | nonzero observed support |
| redfm/it | 21/9/0/0 | 30.0% [16.7%, 47.9%] | 70.0% [52.1%, 83.3%] | 50.0% | SURVIVES | contamination unestablished; not an exclusion rule |
| sredfm/ar | 24/6/0/0 | 20.0% [9.5%, 37.3%] | 80.0% [62.7%, 90.5%] | 50.0% | SURVIVES | contamination unestablished; not an exclusion rule |
| sredfm/ca | 21/9/0/0 | 30.0% [16.7%, 47.9%] | 70.0% [52.1%, 83.3%] | 50.0% | SURVIVES | contamination unestablished; not an exclusion rule |
| sredfm/de | 23/7/0/0 | 23.3% [11.8%, 40.9%] | 76.7% [59.1%, 88.2%] | 57.1% | SURVIVES | nonzero observed support |
| sredfm/el | 21/9/0/0 | 30.0% [16.7%, 47.9%] | 70.0% [52.1%, 83.3%] | 50.0% | SURVIVES | contamination unestablished; not an exclusion rule |
| sredfm/en | 23/7/0/0 | 23.3% [11.8%, 40.9%] | 76.7% [59.1%, 88.2%] | 51.8% | SURVIVES | nonzero observed support |
| sredfm/es | 21/7/2/0 | 23.3% [11.8%, 40.9%] | 70.0% [52.1%, 83.3%] | 52.6% | KILLED | nonzero observed support |
| sredfm/fr | 23/6/1/0 | 20.0% [9.5%, 37.3%] | 76.7% [59.1%, 88.2%] | 50.0% | SURVIVES | contamination unestablished; not an exclusion rule |
| sredfm/hi | 22/8/0/0 | 26.7% [14.2%, 44.4%] | 73.3% [55.6%, 85.8%] | 51.6% | SURVIVES | nonzero observed support |
| sredfm/it | 22/7/1/0 | 23.3% [11.8%, 40.9%] | 73.3% [55.6%, 85.8%] | 59.1% | KILLED | nonzero observed support |
| sredfm/ja | 23/6/1/0 | 20.0% [9.5%, 37.3%] | 76.7% [59.1%, 88.2%] | 54.6% | SURVIVES | nonzero observed support |
| sredfm/ko | 21/9/0/0 | 30.0% [16.7%, 47.9%] | 70.0% [52.1%, 83.3%] | 55.3% | KILLED | contamination unestablished; not an exclusion rule |
| sredfm/nl | 22/8/0/0 | 26.7% [14.2%, 44.4%] | 73.3% [55.6%, 85.8%] | 53.9% | SURVIVES | nonzero observed support |
| sredfm/pl | 21/7/2/0 | 23.3% [11.8%, 40.9%] | 70.0% [52.1%, 83.3%] | 50.0% | SURVIVES | contamination unestablished; not an exclusion rule |
| sredfm/pt | 19/10/1/0 | 33.3% [19.2%, 51.2%] | 63.3% [45.5%, 78.1%] | 57.2% | KILLED | nonzero observed support |
| sredfm/ru | 24/5/1/0 | 16.7% [7.3%, 33.6%] | 80.0% [62.7%, 90.5%] | 52.5% | SURVIVES | nonzero observed support |
| sredfm/sv | 25/5/0/0 | 16.7% [7.3%, 33.6%] | 83.3% [66.4%, 92.7%] | 50.0% | SURVIVES | contamination unestablished; not an exclusion rule |
| sredfm/vi | 22/8/0/0 | 26.7% [14.2%, 44.4%] | 73.3% [55.6%, 85.8%] | 50.0% | SURVIVES | contamination unestablished; not an exclusion rule |
| sredfm/zh | 20/8/2/0 | 26.7% [14.2%, 44.4%] | 66.7% [48.8%, 80.8%] | 52.2% | KILLED | contamination unestablished; not an exclusion rule |

No categorical source/language exclusion is inferred from algebraic zero. The failed conditional signatures and rejected examples identify risk to review with the owner before any verdict enters training. KLUE additionally is outside the existing checked-training loader; using it would require a separately approved input change.

## Explicit negatives

KLUE preserves real NO_RELATION directed entity pairs. One positive predicate is hash-chosen among predicates observed for that exact subject/object type pair in training. Its predicate assignment is synthetic and potentially easier than actual emitted errors; the document and entity pair are not invented. Every chosen positive predicate is false under the released pair label. Prepared REDFM/SREDFM training data contain no explicit negative labels; answer_true/answer_false/confidence metadata are not reinterpreted as negative truth. Existing checked SREDFM files are held-out test documents.

| Source/language | Negative S/U/?/missing | False acceptance (95%) |
|---|---|---|
| klue/ko | 2/28/0/0 | 6.7% [1.8%, 21.3%] |
| redfm/de | 0/0/0/0 | none available |
| redfm/en | 0/0/0/0 | none available |
| redfm/es | 0/0/0/0 | none available |
| redfm/fr | 0/0/0/0 | none available |
| redfm/it | 0/0/0/0 | none available |
| sredfm/ar | 0/0/0/0 | none available |
| sredfm/ca | 0/0/0/0 | none available |
| sredfm/de | 0/0/0/0 | none available |
| sredfm/el | 0/0/0/0 | none available |
| sredfm/en | 0/0/0/0 | none available |
| sredfm/es | 0/0/0/0 | none available |
| sredfm/fr | 0/0/0/0 | none available |
| sredfm/hi | 0/0/0/0 | none available |
| sredfm/it | 0/0/0/0 | none available |
| sredfm/ja | 0/0/0/0 | none available |
| sredfm/ko | 0/0/0/0 | none available |
| sredfm/nl | 0/0/0/0 | none available |
| sredfm/pl | 0/0/0/0 | none available |
| sredfm/pt | 0/0/0/0 | none available |
| sredfm/ru | 0/0/0/0 | none available |
| sredfm/sv | 0/0/0/0 | none available |
| sredfm/vi | 0/0/0/0 | none available |
| sredfm/zh | 0/0/0/0 | none available |

## Rejected labelled-right facts

Total 193. Reviewer error kinds: no_statement: 62; wrong_entity: 69; wrong_relation: 62. Reviewer reasons are not human adjudications; source labels may be wrong. Full documents and every rejection are retained in measurements JSON.

### 1. klue/ko — klue-re-v1_train_06927

Document excerpt: 회의에는 전라북도의장, 도내 10개 대학총장, 전북경찰청을 비롯해 전북교육청, 35사단, 군산지방해양수산청, 국립군산검역소, 전주출입국외국인사무소, 고용노동부 전주지청, 한국공항공사 군산공항, 한국도로공사 전북본부, 코레일 전북본부, 전북버스운송사업조합, ㈜석도국제훼리, 전라북도의사회, 대한병원협회 전라북도병원회, 전라북도약사회 등 26개 기관과 협회가 참여했다.

Fact: **한국공항공사 → klue:org:members → 군산공항** (UTF-8 bytes [233,251] → [252,264]).

Verdict: **unsupported**, no_statement. The document only lists 한국공항공사 and 군산공항 as participating institutions; it does not state that the airport belongs to the organization.

### 2. sredfm/ca — 608096

Document excerpt: Falkenberg (Elster) és un municipi alemany que pertany a l'estat de Brandenburg. Es troba 90 km al sud de Berlín, als marges del riu Schwarze Elster, 16 km a l'est de Torgau, i 13 km al nord-oest de Bad Liebenwerda.

Fact: **Brandenburg → sredfm:located in the administrative territorial entity → alemany** (UTF-8 bytes [69,80] → [36,43]).

Verdict: **unsupported**, wrong_entity. The text states that Falkenberg (Elster) belongs to Brandenburg; it does not state that Brandenburg is located in or belongs to the German entity identified by alemany.

### 3. redfm/it — 1508447-0

Document excerpt: La Confederazione di Bar (in polacco: "Konfederacja barska"; 1768-1772) fu un'associazione di nobili polacchi ("Konfederacja") formata alla fortezza di Bar, in Podolia, nel 1768 per difendere l'indipendenza interna ed esterna della Confederazione Polacco-Lituana contro l'aggressione dell'Impero russo e …

Fact: **Confederazione di Bar → redfm:instance of → Konfederacja** (UTF-8 bytes [3,24] → [112,124]).

Verdict: **unsupported**, wrong_relation. “Konfederacja” is given as the Polish name for the Confederation of Bar, not a type to which it corresponds.

### 4. redfm/de — 189898-0

Document excerpt: Das Lied von Eis und Feuer, im Englischen "A Song of Ice and Fire", ist eine Fantasy-Saga des US-amerikanischen Autors George R. R. Martin. Zwischen 1996 und 2011 sind fünf Bände in der englischen Originalfassung erschienen, zwei weitere sind zum Abschluss der Saga vorgesehen. Die Bücher wu…

Fact: **Das Lied von Eis und Feuer → redfm:country → US-amerikanischen** (UTF-8 bytes [0,26] → [94,111]).

Verdict: **unsupported**, wrong_entity. “US-amerikanischen” describes the author George R. R. Martin, not a country entity associated with the book.

### 5. sredfm/zh — 1860995

Document excerpt: 延祐復科，是元朝于元仁宗在位时恢复科举的历史事件。

皇庆元年（1312年），提倡漢化運動的元仁宗将王約恢复科举的建议列为令甲。皇庆二年（1313年）下诏恢复科举。延祐元年（1314年）8月在全国的17处考场，举行乡试。延祐二年2月和3月相继在都城大都（今北京）举行会试和殿试（廷试），因为本次科举是在延祐年间举行的，史称“延祐復科”。本次科舉以及其后的历次科举均以程朱理學為考試的內容。元朝的科举自延祐復科开始每三年舉辦一次，一直延续到1368年元惠宗（元顺帝）在明朝军队的北伐下逃离大都、元朝灭亡为止，除了1336年和133…

Fact: **延祐 → sredfm:country → 元朝** (UTF-8 bytes [226,232] → [18,24]).

Verdict: **unsupported**, wrong_entity. The object is the Yuan dynasty, not a country; the text does not state a country relation for 延祐.

### 6. redfm/fr — 604103-0

Document excerpt: Namtar (parfois Namtaru ou Namtara) est un dieu mineur chthonien de la mythologie mésopotamienne. Il est le dieu de la mort et le ministre et messager des divinités An, Ereshkigal et Nergal.

Fact: **Ereshkigal → redfm:spouse → Nergal** (UTF-8 bytes [171,181] → [185,191]).

Verdict: **unsupported**, no_statement. The text says Ereshkigal and Nergal are among the divinities served by Namtar, but does not state that they are spouses.

### 7. sredfm/it — 6372534

Document excerpt: Young Person's Guide to History è un programma televisivo statunitense del 2008, creato da Craig Lewis, Peter Girardi e Hugh Davidson, sceneggiato da quest'ultimi assieme a Jason Jordan e prodotto da Funny Garbage.

Lo speciale televisivo, suddiviso …

Fact: **Young Person's Guide to History → sredfm:country of origin → statunitense** (UTF-8 bytes [0,31] → [59,71]).

Verdict: **unsupported**, wrong_entity. Statunitense describes the program as American but is not the country entity denoting its country of origin.

### 8. sredfm/hi — 101951

Document excerpt: बारिशा कोलकाता का एक क्षेत्र है। यह कोलकाता नगर निगम के अधीन आता है।

Fact: **कोलकाता → sredfm:authority → कोलकाता नगर निगम** (UTF-8 bytes [19,40] → [94,138]).

Verdict: **unsupported**, wrong_entity. The document says Barisha is under the Kolkata municipal corporation; it does not state that Kolkata is governed by that corporation.

### 9. sredfm/ko — 1705044

Document excerpt: 폴란드 왕국 왕관령(, )은 중세 말기부터 폴란드의 국왕이 소유했던 영지를 가리키는 용어이다.

1569년 루블린 연합을 통해 폴란드-리투아니아 연방이 수립되기 이전까지 폴란드 왕국 왕관령은 폴란드인이 거주하던 지역, 폴란드의 지배를 받고 있던 지역에 한정되었다.

루블린 연합 이후에는 현재의 우크라이나의 대부분 지역(원래 이 지역에 거주하던 폴란드인 인구는 극소수였고 루블린 연합 이전에는 리투아니아 대공국의 지배를 받았음)이…

Fact: **1569년 → sredfm:point in time → 1569년 ** (UTF-8 bytes [128,135] → [128,136]).

Verdict: **unsupported**, wrong_relation. The document uses 1569 as the date when the union was established, but does not state that the date itself has point in time 1569.

### 10. sredfm/ru — 4065829

Document excerpt: Болеслав II Мазовецкий () (после 1251 — 20 апреля 1313) — князь мазовецкий (1262—1275), плоцкий (1262—1313), черский (1262—1313) и сандомирский (1288—1289). Князь краковский (в 1288 и 1289 гг.). Младший сын князя мазовецкого и серадзского Земовита I и Переяславы Галицкой.

Fact: **1262 → sredfm:point in time → 1262** (UTF-8 bytes [186,190] → [126,130]).

Verdict: **unsupported**, wrong_relation. The two identical 1262 mentions are reign-period dates; the document does not assert a point-in-time relation from one date mention to the other.

### 11. sredfm/el — 314924

Document excerpt: Ο Αλέν Μιμούν ("Alain Mimoun", 1 Ιανουαρίου 1921 - 27 Ιουνίου 2013) ήταν Γάλλος δρομέας και Ολυμπιονίκης του μαραθώνιου.

Fact: **Αλέν Μιμούν → sredfm:country of citizenship → Γάλλος** (UTF-8 bytes [3,24] → [105,117]).

Verdict: **unsupported**, wrong_entity. The object is the adjective “French,” not a country, so it cannot fill the country-of-citizenship endpoint as given.

### 12. sredfm/de — 5117096

Document excerpt: Erich Martin Hering (* 10. November 1893 in Heinersdorf, ehemals Oststernberg (Neumark); † 18. August 1967 in Berlin) war ein deutscher Entomologe, der auf Miniermotten (Gracillariidae) spezialisiert war. Er war Autor eines dreibändigen Bestimmungswerkes für europäische Blattminen. Am Museum für…

Fact: **Erich Martin Hering → sredfm:place of death → Berlin** (UTF-8 bytes [0,19] → [112,118]).

Verdict: **unsupported**, wrong_entity. The document states that Hering died in Groningen; Berlin is mentioned as his workplace, not his death place.

### 13. sredfm/en — 28048523

Document excerpt: …nzalo had destructive impacts in the Lesser Antilles and Bermuda, and it was also the first Category 4 hurricane since Ophelia in 2011 and the strongest in the basin since Igor in 2010. It caused three fatalities in the Lesser Antilles and at least $200 million in damage in Bermuda. The remnants brought flooding and strong winds in Europe, causing three deaths i…

Fact: **2010 → sredfm:point in time → 2010** (UTF-8 bytes [2086,2090] → [2086,2090]).

Verdict: **unsupported**, no_statement. The document contains no statement asserting that 2010 took place in or is a point in time for itself.

### 14. sredfm/fr — 6440170

Document excerpt: Dimítrios Diamantákos (en , né le au Pirée), est un footballeur international grec qui évolue au poste d'avant-centre au Hajduk Split.

Fact: **Dimítrios Diamantákos → sredfm:country of citizenship → grec** (UTF-8 bytes [0,23] → [82,86]).

Verdict: **unsupported**, wrong_entity. The document describes Dimítrios Diamantákos as Greek, but the object is the adjective “grec,” not a country that recognizes him as a citizen.

### 15. sredfm/ja — 99409

Document excerpt: 株式会社クレディセゾン（）は、日本のクレジットカード会社である。 かつては旧セゾングループの中核的存在であった。セゾンとも略記され、本項目でもそのように表記する箇所がある。

Fact: **セゾングループ → sredfm:country → 日本** (UTF-8 bytes [112,133] → [45,51]).

Verdict: **unsupported**, wrong_entity. The document states that the credit-card company is Japanese, but does not state that the Sèzon group is associated with Japan.

### 16. sredfm/vi — 206510

Document excerpt: Makum là một thị xã và là nơi đặt ủy ban khu vực thị xã ("town area committee") của quận Tinsukia thuộc bang Assam, Ấn Độ.

Fact: **bang → sredfm:country → Ấn Độ** (UTF-8 bytes [129,133] → [141,151]).

Verdict: **unsupported**, wrong_entity. The subject span is the generic word “bang” (state), not the named locality, and the document does not assert that this subject is in India.

### 17. redfm/es — 71314-1

Document excerpt: El río Brahmaputra le sirve de frontera norte con el estado de Assam. Meghalaya formaba parte de Assam hasta que el 21 de enero de 1972 se convirtió en un estado independiente.

Fact: **Assam → redfm:shares border with → Meghalaya** (UTF-8 bytes [64,69] → [71,80]).

Verdict: **unsupported**, no_statement. The document states that Meghalaya was part of Assam until becoming independent, but does not state that Assam and Meghalaya share a border.

### 18. sredfm/pl — 1958893

Document excerpt: Michaił Litwinczuk, biał. Міхаіл Літвінчук, ros. Михаил Литвинчук (ur. 21 czerwca 1980) – białoruski piłkarz grający na pozycji napastnika.

Fact: **Michaił Litwinczuk → sredfm:country of citizenship → białoruski** (UTF-8 bytes [0,19] → [124,135]).

Verdict: **unsupported**, wrong_entity. The document describes Michaił Litwinczuk as Belarusian, but the object is an adjective, not a country recognizing him as a citizen.

### 19. sredfm/sv — 2724506

Document excerpt: Trachyguina flebilis är en insektsart som beskrevs av Young 1986. "Trachyguina flebilis" ingår i släktet "Trachyguina" och familjen dvärgstritar. Inga underarter finns listade i Catalogue of Life.

Fact: **dvärgstritar → sredfm:taxon rank → familjen** (UTF-8 bytes [135,148] → [126,134]).

Verdict: **unsupported**, wrong_entity. The object span is the generic word "familjen" (family), not a taxonomic rank asserted as the rank of "dvärgstritar".

### 20. sredfm/nl — 1719041

Document excerpt: Emile Cantillon (Hasselt, 16 februari 1859 - Elsene, 27 april 1917) was een Belgisch beeldhouwer. Hij was vooral actief als portrettist.

Fact: **Hasselt → sredfm:country → Belgisch** (UTF-8 bytes [17,24] → [76,84]).

Verdict: **unsupported**, wrong_entity. The document describes Hasselt as a birthplace and Emile Cantillon as Belgian, but does not state that Hasselt is a country or identify it with Belgium.

## Cost, critic corrections and scope

750 facts, 63 calls, 0 format-only re-asks, 0 missing verdicts; wall 341.964s, summed calls 1358.103s. Usage {"input_tokens":975625,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":62771,"reasoning_output_tokens":28960}. Dollar price unavailable. GPU seconds0; pause0; no service action.

The independent critic required preserving prepared non-NO_RELATION positives, stratifying source contamination before pooling, distinguishing zero-support ignorance from approval, and enforcing population/reviewer/implementation contracts. These changes and parent engineering interpretation preceded registration/payment. Existing H029 Spanish examples include apparent entailment failures (a football division rejected as having sport football); Dutch country labels can use adjectival endpoints. No prompt was tuned on these cases.

The initial host ontology path was absent, so the pinned local ontology was copied byte-for-byte. A preliminary CPU scan exceeded its SSH wrapper's 300s deadline and was abandoned without using its output or requesting reviews; its full elapsed cost was not retained. The corrected final CPU-only sampling/transfer took 1284.750s. The registered offline decision/transfer command took 46.10s. Corrected label semantics and equivalent cheaper top-document selection avoided hashing discarded relations. No reviewer arm or weaker measurement was substituted. Selected raw training lines are retained verbatim. Decisions come only from decide.mjs through the registered offline runner.

