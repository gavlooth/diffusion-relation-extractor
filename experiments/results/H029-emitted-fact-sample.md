# H029-emitted-fact-sample

Evaluation data only: reviewed labels must never enter training.

One checkpoint (5904), one blinded gpt-5.6-luna low-effort pass. No training or model change; GPU use: zero.

## Computed source decisions

- redfm step 1: **SURVIVES**. Optimistic support minus fixed native-label precision -0.8707, 95% interval [-0.9971, -0.1265].
- redfm step 4: **SURVIVES**. Optimistic support minus fixed native-label precision -0.9178, 95% interval [-0.9983, -0.1450].
- sredfm step 1: **SURVIVES**. Optimistic support minus fixed native-label precision -0.8487, 95% interval [-0.9952, -0.0978].
- sredfm step 4: **SURVIVES**. Optimistic support minus fixed native-label precision -0.9051, 95% interval [-0.9967, -0.1134].

The registered lower-support guess survives only where that interval is entirely below zero, even treating uncertain votes as supported. This compares reviewed raw-fact support with native-label triple precision; it is not model improvement. KLUE has no usable positive baseline (first0/0, last0/1); descriptive estimates only. Sources never rescue one another.

The judged native-triple baselines are REDFM21/21→23/23 and SREDFM67/67→68/68. Overall unknown-output support is estimated at12.1–14.5% first-step and7.4–9.1% last-step, but the registered conservative95% intervals span roughly0.3–90.9% and0.2–89.5%. These point estimates are not precise human-truth estimates; reviewer agreement with labels is only66/85 (77.6%,95% interval67.7–85.2%). The source-specific lower-than100% signatures survive, not a claim of improved model quality or established harmful refinement.

## Random-sample support precision

Cells show n; supported/unsupported/uncertain; pessimistic precision95% interval to optimistic precision95% interval. Estimates weight each source/language/first-only/both/last-only cell by its frozen population. Intervals use simultaneous exact hypergeometric inversion and are deliberately conservative.

| Source/language | First step | Last step |
|---|---|---|
| klue/ko | 8; 0/8/0; 0.0% [0.0%, 68.2%] to 0.0% [0.0%, 68.2%] | 8; 0/8/0; 0.0% [0.0%, 71.0%] to 0.0% [0.0%, 71.0%] |
| redfm/ar | 8; 1/7/0; 12.8% [0.3%, 80.4%] to 12.8% [0.3%, 80.4%] | 8; 0/8/0; 0.0% [0.0%, 72.8%] to 0.0% [0.0%, 72.8%] |
| redfm/de | 8; 0/8/0; 0.0% [0.0%, 72.8%] to 0.0% [0.0%, 72.8%] | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] |
| redfm/en | 8; 2/6/0; 27.5% [1.9%, 85.7%] to 27.5% [1.9%, 85.7%] | 8; 2/5/1; 20.2% [1.4%, 82.4%] to 35.1% [1.6%, 91.7%] |
| redfm/es | 8; 2/6/0; 25.0% [0.5%, 88.2%] to 25.0% [0.5%, 88.2%] | 8; 1/7/0; 10.6% [0.2%, 79.2%] to 10.6% [0.2%, 79.2%] |
| redfm/fr | 8; 1/7/0; 13.0% [0.2%, 80.8%] to 13.0% [0.2%, 80.8%] | 8; 1/7/0; 11.2% [0.2%, 79.7%] to 11.2% [0.2%, 79.7%] |
| redfm/it | 8; 1/7/0; 12.4% [0.2%, 80.5%] to 12.4% [0.2%, 80.5%] | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] |
| redfm/zh | 8; 0/8/0; 0.0% [0.0%, 72.5%] to 0.0% [0.0%, 72.5%] | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] |
| sredfm/ar | 8; 0/8/0; 0.0% [0.0%, 72.6%] to 0.0% [0.0%, 72.6%] | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] |
| sredfm/ca | 8; 1/7/0; 16.6% [0.2%, 83.0%] to 16.6% [0.2%, 83.0%] | 8; 0/8/0; 0.0% [0.0%, 72.9%] to 0.0% [0.0%, 72.9%] |
| sredfm/de | 8; 1/7/0; 11.7% [0.2%, 80.0%] to 11.7% [0.2%, 80.0%] | 8; 2/6/0; 25.0% [0.4%, 88.2%] to 25.0% [0.4%, 88.2%] |
| sredfm/el | 8; 1/7/0; 14.3% [0.3%, 81.4%] to 14.3% [0.3%, 81.4%] | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] |
| sredfm/en | 8; 2/5/1; 25.0% [0.3%, 88.4%] to 40.4% [2.1%, 93.5%] | 8; 1/7/0; 7.0% [0.1%, 77.3%] to 7.0% [0.1%, 77.3%] |
| sredfm/es | 8; 1/6/1; 9.9% [0.2%, 78.9%] to 25.0% [0.4%, 88.4%] | 8; 1/7/0; 9.7% [0.2%, 78.8%] to 9.7% [0.2%, 78.8%] |
| sredfm/fr | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] |
| sredfm/hi | 8; 1/7/0; 11.3% [0.3%, 79.4%] to 11.3% [0.3%, 79.4%] | 8; 1/7/0; 6.2% [0.2%, 76.6%] to 6.2% [0.2%, 76.6%] |
| sredfm/it | 8; 3/5/0; 32.5% [5.0%, 84.5%] to 32.5% [5.0%, 84.5%] | 8; 3/5/0; 30.9% [4.8%, 83.9%] to 30.9% [4.8%, 83.9%] |
| sredfm/ja | 8; 0/8/0; 0.0% [0.0%, 72.5%] to 0.0% [0.0%, 72.5%] | 8; 1/7/0; 16.8% [0.2%, 83.3%] to 16.8% [0.2%, 83.3%] |
| sredfm/ko | 8; 0/7/1; 0.0% [0.0%, 72.3%] to 15.1% [0.3%, 81.7%] | 8; 0/7/1; 0.0% [0.0%, 72.8%] to 19.2% [0.2%, 84.8%] |
| sredfm/nl | 8; 1/7/0; 12.6% [0.2%, 80.7%] to 12.6% [0.2%, 80.7%] | 8; 1/7/0; 14.4% [0.2%, 81.8%] to 14.4% [0.2%, 81.8%] |
| sredfm/pl | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] |
| sredfm/pt | 8; 3/5/0; 27.4% [4.3%, 82.8%] to 27.4% [4.3%, 82.8%] | 8; 3/5/0; 25.0% [3.9%, 81.9%] to 25.0% [3.9%, 81.9%] |
| sredfm/ru | 8; 1/7/0; 11.0% [0.2%, 79.5%] to 11.0% [0.2%, 79.5%] | 8; 1/7/0; 9.6% [0.2%, 78.7%] to 9.6% [0.2%, 78.7%] |
| sredfm/sv | 8; 0/8/0; 0.0% [0.0%, 72.5%] to 0.0% [0.0%, 72.5%] | 8; 0/8/0; 0.0% [0.0%, 72.7%] to 0.0% [0.0%, 72.7%] |
| sredfm/vi | 8; 1/7/0; 17.5% [0.2%, 83.9%] to 17.5% [0.2%, 83.9%] | 8; 0/8/0; 0.0% [0.0%, 73.0%] to 0.0% [0.0%, 73.0%] |
| sredfm/zh | 8; 0/7/1; 0.0% [0.0%, 72.5%] to 11.3% [0.3%, 79.6%] | 8; 0/7/1; 0.0% [0.0%, 72.8%] to 8.4% [0.2%, 78.1%] |
| klue/all | 8; 0/8/0; 0.0% [0.0%, 68.2%] to 0.0% [0.0%, 68.2%] | 8; 0/8/0; 0.0% [0.0%, 71.0%] to 0.0% [0.0%, 71.0%] |
| redfm/all | 56; 7/49/0; 12.9% [0.3%, 87.3%] to 12.9% [0.3%, 87.3%] | 56; 4/51/1; 6.0% [0.1%, 84.6%] to 8.2% [0.2%, 85.5%] |
| sredfm/all | 144; 16/124/4; 11.9% [0.4%, 89.3%] to 15.1% [0.5%, 90.2%] | 144; 14/128/2; 7.9% [0.3%, 88.1%] to 9.5% [0.3%, 88.7%] |
| overall/all | 208; 23/181/4; 12.1% [0.3%, 90.2%] to 14.5% [0.4%, 90.9%] | 208; 18/187/3; 7.4% [0.2%, 88.9%] to 9.1% [0.3%, 89.5%] |

No verdict after the registered format-only requests: 0/397. These outcomes count with uncertain votes: unsupported in the pessimistic interpretation, supported in the optimistic interpretation. Their per-cell counts are retained in JSON.

## Implied unjudged emitted facts per document

These are counts of true/false *unjudged* exact raw facts, not native judged triples. The intervals combine uncertain votes both ways. The overall denominator is the52 partial-source exposures; native54 also contains two ReDocRED exposures.

| Source/language | First: true range [95%]; false range [95%] | Last: true range [95%]; false range [95%] |
|---|---|---|
| klue/ko | 0.0–0.0 [0.0, 22.5]; 33.0–33.0 [10.5, 33.0] | 0.0–0.0 [0.0, 57.5]; 81.0–81.0 [23.5, 81.0] |
| redfm/ar | 20.3–20.3 [0.5, 127.5]; 138.3–138.3 [31.0, 158.0] | 0.0–0.0 [0.0, 176.5]; 242.5–242.5 [66.0, 242.5] |
| redfm/de | 0.0–0.0 [0.0, 160.5]; 220.5–220.5 [60.0, 220.5] | 0.0–0.0 [0.0, 182.5]; 251.0–251.0 [68.5, 251.0] |
| redfm/en | 51.0–51.0 [3.5, 159.0]; 134.5–134.5 [26.5, 182.0] | 51.0–88.6 [3.5, 231.5]; 163.9–201.5 [21.0, 249.0] |
| redfm/es | 51.9–51.9 [1.0, 183.0]; 155.6–155.6 [24.5, 206.5] | 26.1–26.1 [0.5, 196.0]; 221.4–221.4 [51.5, 247.0] |
| redfm/fr | 27.6–27.6 [0.5, 172.0]; 185.4–185.4 [41.0, 212.5] | 27.6–27.6 [0.5, 196.5]; 218.9–218.9 [50.0, 246.0] |
| redfm/it | 26.0–26.0 [0.5, 169.0]; 184.0–184.0 [41.0, 209.5] | 0.0–0.0 [0.0, 181.5]; 249.5–249.5 [68.0, 249.5] |
| redfm/zh | 0.0–0.0 [0.0, 125.0]; 172.5–172.5 [47.5, 172.5] | 0.0–0.0 [0.0, 176.0]; 242.0–242.0 [66.0, 242.0] |
| sredfm/ar | 0.0–0.0 [0.0, 143.0]; 197.0–197.0 [54.0, 197.0] | 0.0–0.0 [0.0, 177.5]; 244.0–244.0 [66.5, 244.0] |
| sredfm/ca | 45.5–45.5 [0.5, 227.5]; 228.5–228.5 [46.5, 273.5] | 0.0–0.0 [0.0, 258.0]; 354.0–354.0 [96.0, 354.0] |
| sredfm/de | 26.4–26.4 [0.5, 180.0]; 198.6–198.6 [45.0, 224.5] | 61.5–61.5 [1.0, 217.0]; 184.5–184.5 [29.0, 245.0] |
| sredfm/el | 25.9–25.9 [0.5, 147.0]; 154.6–154.6 [33.5, 180.0] | 0.0–0.0 [0.0, 179.5]; 247.0–247.0 [67.5, 247.0] |
| sredfm/en | 76.8–124.0 [1.0, 287.0]; 183.0–230.3 [20.0, 306.0] | 29.5–29.5 [0.5, 324.0]; 389.5–389.5 [95.0, 418.5] |
| sredfm/es | 24.5–61.6 [0.5, 218.0]; 184.9–222.0 [28.5, 246.0] | 24.5–24.5 [0.5, 198.5]; 227.5–227.5 [53.5, 251.5] |
| sredfm/fr | 0.0–0.0 [0.0, 165.5]; 227.5–227.5 [62.0, 227.5] | 0.0–0.0 [0.0, 181.5]; 249.5–249.5 [68.0, 249.5] |
| sredfm/hi | 16.5–16.5 [0.5, 115.5]; 129.0–129.0 [30.0, 145.0] | 16.5–16.5 [0.5, 204.5]; 250.5–250.5 [62.5, 266.5] |
| sredfm/it | 77.6–77.6 [12.0, 201.5]; 160.9–160.9 [37.0, 226.5] | 77.6–77.6 [12.0, 210.5]; 173.4–173.4 [40.5, 239.0] |
| sredfm/ja | 0.0–0.0 [0.0, 131.5]; 181.5–181.5 [50.0, 181.5] | 41.8–41.8 [0.5, 207.0]; 206.8–206.8 [41.5, 248.0] |
| sredfm/ko | 0.0–27.3 [0.0, 147.5]; 153.3–180.5 [33.0, 180.5] | 0.0–58.8 [0.0, 260.0]; 247.8–306.5 [46.5, 306.5] |
| sredfm/nl | 27.1–27.1 [0.5, 173.0]; 187.4–187.4 [41.5, 214.0] | 36.0–36.0 [0.5, 204.5]; 214.0–214.0 [45.5, 249.5] |
| sredfm/pl | 0.0–0.0 [0.0, 177.5]; 244.0–244.0 [66.5, 244.0] | 0.0–0.0 [0.0, 184.0]; 253.0–253.0 [69.0, 253.0] |
| sredfm/pt | 86.6–86.6 [13.5, 261.5]; 229.4–229.4 [54.5, 302.5] | 86.6–86.6 [13.5, 283.5]; 259.4–259.4 [62.5, 332.5] |
| sredfm/ru | 23.4–23.4 [0.5, 168.5]; 188.6–188.6 [43.5, 211.5] | 23.4–23.4 [0.5, 192.0]; 220.6–220.6 [52.0, 243.5] |
| sredfm/sv | 0.0–0.0 [0.0, 143.5]; 198.0–198.0 [54.5, 198.0] | 0.0–0.0 [0.0, 178.0]; 245.0–245.0 [67.0, 245.0] |
| sredfm/vi | 54.3–54.3 [0.5, 260.5]; 256.3–256.3 [50.0, 310.0] | 0.0–0.0 [0.0, 260.0]; 356.0–356.0 [96.0, 356.0] |
| sredfm/zh | 0.0–19.1 [0.0, 134.5]; 149.9–169.0 [34.5, 169.0] | 0.0–19.1 [0.0, 178.0]; 208.9–228.0 [50.0, 228.0] |
| klue/all | 0.0–0.0 [0.0, 22.5]; 33.0–33.0 [10.5, 33.0] | 0.0–0.0 [0.0, 57.5]; 81.0–81.0 [23.5, 81.0] |
| redfm/all | 25.3–25.3 [0.6, 170.6]; 170.1–170.1 [24.7, 194.8] | 15.0–20.3 [0.4, 211.5]; 227.0–232.4 [35.9, 247.0] |
| sredfm/all | 26.9–34.2 [0.9, 203.9]; 191.8–199.1 [22.1, 225.1] | 22.1–26.4 [0.9, 246.6]; 251.7–256.1 [31.5, 277.3] |
| overall/all | 25.4–30.5 [0.7, 191.1]; 179.8–184.9 [19.2, 209.6] | 19.3–23.8 [0.6, 234.8]; 238.5–243.0 [27.5, 261.6] |

## All partial-source emitted facts including known labels

This table adds exact raw known-right/known-wrong facts under the explicit assumption that those source labels are correct. It is not an independent review of unsampled labelled facts.

| Source/language | First: true [95%]; false [95%]; precision range [95%] | Last: true [95%]; false [95%]; precision range [95%] |
|---|---|---|
| klue/ko | 0.0–0.0 [0.0, 22.5]; 33.0–33.0 [10.5, 33.0]; 0.0%–0.0% [0.0%, 68.2%] | 0.0–0.0 [0.0, 57.5]; 81.5–81.5 [24.0, 81.5]; 0.0%–0.0% [0.0%, 70.6%] |
| redfm/ar | 20.8–20.8 [1.0, 128.0]; 138.3–138.3 [31.0, 158.0]; 13.1%–13.1% [0.6%, 80.5%] | 1.5–1.5 [1.5, 178.0]; 242.5–242.5 [66.0, 242.5]; 0.6%–0.6% [0.6%, 73.0%] |
| redfm/de | 1.0–1.0 [1.0, 161.5]; 220.5–220.5 [60.0, 220.5]; 0.5%–0.5% [0.5%, 72.9%] | 1.0–1.0 [1.0, 183.5]; 251.0–251.0 [68.5, 251.0]; 0.4%–0.4% [0.4%, 72.8%] |
| redfm/en | 52.0–52.0 [4.5, 160.0]; 134.5–134.5 [26.5, 182.0]; 27.9%–27.9% [2.4%, 85.8%] | 52.5–90.1 [5.0, 233.0]; 163.9–201.5 [21.0, 249.0]; 20.7%–35.5% [2.0%, 91.7%] |
| redfm/es | 53.4–53.4 [2.5, 184.5]; 155.6–155.6 [24.5, 206.5]; 25.5%–25.5% [1.2%, 88.3%] | 27.6–27.6 [2.0, 197.5]; 221.4–221.4 [51.5, 247.0]; 11.1%–11.1% [0.8%, 79.3%] |
| redfm/fr | 31.1–31.1 [4.0, 175.5]; 185.4–185.4 [41.0, 212.5]; 14.4%–14.4% [1.8%, 81.1%] | 30.6–30.6 [3.5, 199.5]; 218.9–218.9 [50.0, 246.0]; 12.3%–12.3% [1.4%, 80.0%] |
| redfm/it | 27.0–27.0 [1.5, 170.0]; 184.0–184.0 [41.0, 209.5]; 12.8%–12.8% [0.7%, 80.6%] | 1.0–1.0 [1.0, 182.5]; 249.5–249.5 [68.0, 249.5]; 0.4%–0.4% [0.4%, 72.9%] |
| redfm/zh | 2.0–2.0 [2.0, 127.0]; 172.5–172.5 [47.5, 172.5]; 1.1%–1.1% [1.1%, 72.8%] | 2.0–2.0 [2.0, 178.0]; 242.0–242.0 [66.0, 242.0]; 0.8%–0.8% [0.8%, 73.0%] |
| sredfm/ar | 0.5–0.5 [0.5, 143.5]; 197.0–197.0 [54.0, 197.0]; 0.3%–0.3% [0.3%, 72.7%] | 0.0–0.0 [0.0, 177.5]; 244.0–244.0 [66.5, 244.0]; 0.0%–0.0% [0.0%, 72.7%] |
| sredfm/ca | 46.0–46.0 [1.0, 228.0]; 228.5–228.5 [46.5, 273.5]; 16.8%–16.8% [0.4%, 83.1%] | 0.5–0.5 [0.5, 258.5]; 354.0–354.0 [96.0, 354.0]; 0.1%–0.1% [0.1%, 72.9%] |
| sredfm/de | 28.4–28.4 [2.5, 182.0]; 198.6–198.6 [45.0, 224.5]; 12.5%–12.5% [1.1%, 80.2%] | 63.0–63.0 [2.5, 218.5]; 184.5–184.5 [29.0, 245.0]; 25.5%–25.5% [1.0%, 88.3%] |
| sredfm/el | 26.4–26.4 [1.0, 147.5]; 154.6–154.6 [33.5, 180.0]; 14.6%–14.6% [0.6%, 81.5%] | 1.0–1.0 [1.0, 180.5]; 247.0–247.0 [67.5, 247.0]; 0.4%–0.4% [0.4%, 72.8%] |
| sredfm/en | 78.8–126.0 [3.0, 289.0]; 183.0–230.3 [20.0, 306.0]; 25.5%–40.8% [1.0%, 93.5%] | 32.5–32.5 [3.5, 327.0]; 389.5–389.5 [95.0, 418.5]; 7.7%–7.7% [0.8%, 77.5%] |
| sredfm/es | 26.5–63.6 [2.5, 220.0]; 184.9–222.0 [28.5, 246.0]; 10.7%–25.6% [1.0%, 88.5%] | 27.0–27.0 [3.0, 201.0]; 227.5–227.5 [53.5, 251.5]; 10.6%–10.6% [1.2%, 79.0%] |
| sredfm/fr | 3.0–3.0 [3.0, 168.5]; 227.5–227.5 [62.0, 227.5]; 1.3%–1.3% [1.3%, 73.1%] | 2.5–2.5 [2.5, 184.0]; 249.5–249.5 [68.0, 249.5]; 1.0%–1.0% [1.0%, 73.0%] |
| sredfm/hi | 17.0–17.0 [1.0, 116.0]; 129.0–129.0 [30.0, 145.0]; 11.6%–11.6% [0.7%, 79.5%] | 16.5–16.5 [0.5, 204.5]; 250.5–250.5 [62.5, 266.5]; 6.2%–6.2% [0.2%, 76.6%] |
| sredfm/it | 80.6–80.6 [15.0, 204.5]; 160.9–160.9 [37.0, 226.5]; 33.4%–33.4% [6.2%, 84.7%] | 80.6–80.6 [15.0, 213.5]; 173.4–173.4 [40.5, 239.0]; 31.7%–31.7% [5.9%, 84.1%] |
| sredfm/ja | 0.5–0.5 [0.5, 132.0]; 181.5–181.5 [50.0, 181.5]; 0.3%–0.3% [0.3%, 72.5%] | 42.3–42.3 [1.0, 207.5]; 206.8–206.8 [41.5, 248.0]; 17.0%–17.0% [0.4%, 83.3%] |
| sredfm/ko | 1.5–28.8 [1.5, 149.0]; 153.3–180.5 [33.0, 180.5]; 0.8%–15.8% [0.8%, 81.9%] | 2.0–60.8 [2.0, 262.0]; 247.8–306.5 [46.5, 306.5]; 0.6%–19.7% [0.6%, 84.9%] |
| sredfm/nl | 31.6–31.6 [5.0, 177.5]; 187.4–187.4 [41.5, 214.0]; 14.4%–14.4% [2.3%, 81.1%] | 40.5–40.5 [5.0, 209.0]; 214.0–214.0 [45.5, 249.5]; 15.9%–15.9% [2.0%, 82.1%] |
| sredfm/pl | 1.5–1.5 [1.5, 179.0]; 244.0–244.0 [66.5, 244.0]; 0.6%–0.6% [0.6%, 72.9%] | 1.0–1.0 [1.0, 185.0]; 253.0–253.0 [69.0, 253.0]; 0.4%–0.4% [0.4%, 72.8%] |
| sredfm/pt | 89.1–89.1 [16.0, 264.0]; 229.4–229.4 [54.5, 302.5]; 28.0%–28.0% [5.0%, 82.9%] | 89.1–89.1 [16.0, 286.0]; 259.4–259.4 [62.5, 332.5]; 25.6%–25.6% [4.6%, 82.1%] |
| sredfm/ru | 25.9–25.9 [3.0, 171.0]; 188.6–188.6 [43.5, 211.5]; 12.1%–12.1% [1.4%, 79.7%] | 25.9–25.9 [3.0, 194.5]; 220.6–220.6 [52.0, 243.5]; 10.5%–10.5% [1.2%, 78.9%] |
| sredfm/sv | 3.0–3.0 [3.0, 146.5]; 198.0–198.0 [54.5, 198.0]; 1.5%–1.5% [1.5%, 72.9%] | 3.5–3.5 [3.5, 181.5]; 245.0–245.0 [67.0, 245.0]; 1.4%–1.4% [1.4%, 73.0%] |
| sredfm/vi | 55.3–55.3 [1.5, 261.5]; 256.3–256.3 [50.0, 310.0]; 17.7%–17.7% [0.5%, 83.9%] | 1.0–1.0 [1.0, 261.0]; 356.0–356.0 [96.0, 356.0]; 0.3%–0.3% [0.3%, 73.1%] |
| sredfm/zh | 2.5–21.6 [2.5, 137.0]; 149.9–169.0 [34.5, 169.0]; 1.5%–12.6% [1.5%, 79.9%] | 2.5–21.6 [2.5, 180.5]; 208.9–228.0 [50.0, 228.0]; 1.1%–9.4% [1.1%, 78.3%] |
| klue/all | 0.0–0.0 [0.0, 22.5]; 33.0–33.0 [10.5, 33.0]; 0.0%–0.0% [0.0%, 68.2%] | 0.0–0.0 [0.0, 57.5]; 81.5–81.5 [24.0, 81.5]; 0.0%–0.0% [0.0%, 70.6%] |
| redfm/all | 26.8–26.8 [2.1, 172.1]; 170.1–170.1 [24.7, 194.8]; 13.6%–13.6% [1.1%, 87.4%] | 16.6–22.0 [2.0, 213.1]; 227.0–232.4 [35.9, 247.0]; 6.7%–8.8% [0.8%, 85.6%] |
| sredfm/all | 28.8–36.0 [2.8, 205.7]; 191.8–199.1 [22.1, 225.1]; 12.6%–15.8% [1.2%, 90.3%] | 24.0–28.3 [2.8, 248.5]; 251.7–256.1 [31.5, 277.3]; 8.6%–10.1% [1.0%, 88.7%] |
| overall/all | 27.1–32.2 [2.4, 192.8]; 179.8–184.9 [19.2, 209.6]; 12.8%–15.2% [1.1%, 90.9%] | 21.1–25.5 [2.4, 236.5]; 238.5–243.0 [27.5, 261.7]; 8.0%–9.7% [0.9%, 89.6%] |

## Reviewer agreement with source labels

| Group | n | Agree | Uncertain | Agreement95% Wilson interval |
|---|---:|---:|---:|---|
| overall | 85 | 66 | 2 | 77.6% [67.7%, 85.2%] |
| klue | 1 | 1 | 0 | 100.0% [20.7%, 100.0%] |
| redfm | 22 | 17 | 0 | 77.3% [56.6%, 89.9%] |
| redocred | 8 | 5 | 0 | 62.5% [30.6%, 86.3%] |
| sredfm | 54 | 43 | 2 | 79.6% [67.1%, 88.2%] |
| right | 80 | 61 | 2 | 76.3% [65.9%, 84.2%] |
| wrong | 5 | 5 | 0 | 100.0% [56.6%, 100.0%] |
| klue/ko | 1 | 1 | 0 | 100.0% [20.7%, 100.0%] |
| redfm/ar | 3 | 3 | 0 | 100.0% [43.9%, 100.0%] |
| redfm/de | 2 | 2 | 0 | 100.0% [34.2%, 100.0%] |
| redfm/en | 4 | 3 | 0 | 75.0% [30.1%, 95.4%] |
| redfm/es | 3 | 0 | 0 | 0.0% [0.0%, 56.1%] |
| redfm/fr | 4 | 4 | 0 | 100.0% [51.0%, 100.0%] |
| redfm/it | 2 | 2 | 0 | 100.0% [34.2%, 100.0%] |
| redfm/zh | 4 | 3 | 0 | 75.0% [30.1%, 95.4%] |
| redocred/en | 8 | 5 | 0 | 62.5% [30.6%, 86.3%] |
| sredfm/ar | 1 | 1 | 0 | 100.0% [20.7%, 100.0%] |
| sredfm/ca | 1 | 1 | 0 | 100.0% [20.7%, 100.0%] |
| sredfm/de | 4 | 4 | 0 | 100.0% [51.0%, 100.0%] |
| sredfm/el | 2 | 2 | 0 | 100.0% [34.2%, 100.0%] |
| sredfm/en | 3 | 3 | 0 | 100.0% [43.9%, 100.0%] |
| sredfm/es | 4 | 4 | 0 | 100.0% [51.0%, 100.0%] |
| sredfm/fr | 4 | 3 | 0 | 75.0% [30.1%, 95.4%] |
| sredfm/hi | 1 | 1 | 0 | 100.0% [20.7%, 100.0%] |
| sredfm/it | 4 | 3 | 0 | 75.0% [30.1%, 95.4%] |
| sredfm/ja | 1 | 0 | 0 | 0.0% [0.0%, 79.3%] |
| sredfm/ko | 4 | 3 | 1 | 75.0% [30.1%, 95.4%] |
| sredfm/nl | 4 | 1 | 0 | 25.0% [4.6%, 69.9%] |
| sredfm/pl | 3 | 3 | 0 | 100.0% [43.9%, 100.0%] |
| sredfm/pt | 4 | 4 | 0 | 100.0% [51.0%, 100.0%] |
| sredfm/ru | 4 | 2 | 0 | 50.0% [15.0%, 85.0%] |
| sredfm/sv | 4 | 3 | 1 | 75.0% [30.1%, 95.4%] |
| sredfm/vi | 2 | 2 | 0 | 100.0% [34.2%, 100.0%] |
| sredfm/zh | 4 | 3 | 0 | 75.0% [30.1%, 95.4%] |

Source labels can be wrong. Labelled emitted facts are easier than typical unjudged facts. Controls contain80 right and only five wrong facts: one KLUE Korean and four ReDocRED English. There are no known-wrong REDFM/SREDFM controls; negative agreement does not transfer across languages and these figures do not establish reviewer accuracy on unknowns.

## Unsupported sample labels

| Error kind | Count |
|---|---:|
| wrong_relation | 127 |
| wrong_entity | 113 |
| no_statement | 40 |

| Relation | Count |
|---|---:|
| sredfm:instance of | 23 |
| sredfm:part of | 20 |
| sredfm:country | 13 |
| redfm:part of | 12 |
| sredfm:follows | 9 |
| sredfm:located in the administrative territorial entity | 9 |
| sredfm:author | 8 |
| redfm:follows | 7 |
| sredfm:official language | 7 |
| sredfm:parent taxon | 7 |
| klue:org:alternate_names | 6 |
| redfm:country | 6 |
| redfm:instance of | 6 |
| redfm:location | 6 |
| redfm:inception | 5 |
| sredfm:named after | 5 |
| sredfm:notable work | 5 |
| sredfm:point in time | 5 |
| sredfm:subclass of | 5 |
| redfm:notable work | 4 |
| redfm:participant | 4 |
| sredfm:constellation | 4 |
| sredfm:country of citizenship | 4 |
| sredfm:country of origin | 4 |
| sredfm:occupation | 4 |
| redfm:cast member | 3 |
| redfm:director | 3 |
| redfm:sport | 3 |
| sredfm:characters | 3 |
| sredfm:date of death | 3 |
| sredfm:diplomatic relation | 3 |
| sredfm:genre | 3 |
| sredfm:language used | 3 |
| sredfm:mouth of the watercourse | 3 |
| sredfm:place of birth | 3 |
| sredfm:replaces | 3 |
| redfm:author | 2 |
| redfm:country of citizenship | 2 |
| redfm:mouth of the watercourse | 2 |
| redfm:named after | 2 |
| redfm:occupation | 2 |
| redfm:replaces | 2 |
| sredfm:child | 2 |
| sredfm:developer | 2 |
| sredfm:member of | 2 |
| sredfm:platform | 2 |
| klue:org:founded_by | 1 |
| klue:org:member_of | 1 |
| klue:org:product | 1 |
| klue:org:top_members/employees | 1 |
| klue:per:alternate_names | 1 |
| klue:per:employee_of | 1 |
| redfm:child | 1 |
| redfm:founded by | 1 |
| redfm:genre | 1 |
| redfm:owned by | 1 |
| redfm:shares border with | 1 |
| sredfm:applies to jurisdiction | 1 |
| sredfm:creator | 1 |
| sredfm:currency | 1 |
| sredfm:different from | 1 |
| sredfm:director | 1 |
| sredfm:discoverer or inventor | 1 |
| sredfm:head of government | 1 |
| sredfm:headquarters location | 1 |
| sredfm:heritage designation | 1 |
| sredfm:industry | 1 |
| sredfm:legislative body | 1 |
| sredfm:located in or next to body of water | 1 |
| sredfm:located on terrain feature | 1 |
| sredfm:location | 1 |
| sredfm:location of formation | 1 |
| sredfm:main subject | 1 |
| sredfm:manufacturer | 1 |
| sredfm:member of political party | 1 |
| sredfm:operating area | 1 |
| sredfm:original language of film or TV show | 1 |
| sredfm:part of the series | 1 |
| sredfm:participant | 1 |
| sredfm:place of death | 1 |
| sredfm:position held | 1 |
| sredfm:publication date | 1 |
| sredfm:sports season of league or competition | 1 |
| sredfm:stock exchange | 1 |
| sredfm:taxon rank | 1 |

These are unweighted reviewed occurrence counts from the same votes, not additional reviews.

## Score quarters of reviewed unknown facts

Descriptive sample-only counts, low to high own-slot log odds. If the same raw fact has several selected slots, use its largest saved own-slot log odds. No threshold or ranking inference is made.

| Quarter | First n; S/U/?; precision range | Last n; S/U/?; precision range |
|---|---|---|
| 1 | 52; 3/49/0; 5.8%–5.8% | 52; 1/50/1; 1.9%–3.8% |
| 2 | 52; 2/47/3; 3.8%–9.6% | 52; 1/49/2; 1.9%–5.8% |
| 3 | 52; 6/45/1; 11.5%–13.5% | 52; 4/48/0; 7.7%–7.7% |
| 4 | 52; 12/40/0; 23.1%–23.1% | 52; 12/40/0; 23.1%–23.1% |

## Repeat consistency and review cost

Aborted-pass versus fresh-pass exact three-category agreement: 314/336 = 93.5%, 95% Wilson interval [90.3%, 95.6%]. New-pass no-verdict outcomes among those facts: 0, counted as disagreement. This is repeat consistency, not accuracy, and never enters a gate. H028 class shares remain untallied.

H028 was withdrawn for a wrapper defect: optional error-kind metadata on two uncertain votes was treated as fatal and killed in-flight batches. This registered fresh full pass was required to obtain the measurement, not an optional extra test. Only fresh-pass labels enter precision and decisions. Metadata is now nonfatal; batch format failures never terminate other batches; at most two whole-batch format-only re-asks precede explicit no-verdict outcomes.

Aborted H028 pass: 163.705s; completed-call measured usage {"input_tokens":458203,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":30024,"reasoning_output_tokens":13931}. Interrupted-call cost remains unavailable.
Fresh pass: 205.896s; measured usage {"input_tokens":554702,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":36684,"reasoning_output_tokens":17599}. All attempt costs, including format re-asks, are included.
Fact-free setup checks: {"fact_free_requests":3,"input_tokens":41367,"output_tokens":15,"usd":null}. Dollar cost unavailable. GPU use0seconds and no service action across both passes.

## Unchanged native validation context

| Metric | First step | Last step |
|---|---:|---:|
| TP / FP / missed | 93/13/194 | 107/44/180 |
| F1 | 0.473282 | 0.488584 |
| Fixed-target gold log probability | -5.018110 | -5.306086 |

## Limits and provenance

One frozen checkpoint and54 document exposures (53 canonical records);312 random unknown exposure-facts and85 unmarked controls,397 unique reviews. Survey intervals condition on these documents and fixed reviewer outcomes; they do not cover checkpoint choice, future documents or reviewer mistakes. The native-label baseline is an exhaustive frozen count, so conditional count noise is zero; supplementary Wilson intervals in JSON are descriptive, not document-cluster or reviewer uncertainty. Entity-triple baseline and raw-fact target populations differ, as do their document/language mixtures. No causal explanation follows.

All actual-step rows are post duplicate/ontology selection. Sample metadata retains own-slot odds,1-P(EMPTY), exact fact probability, slot and kept=true at every saved first/last readout. Missing other-step/rejected-candidate data remain null. Reviewer requests omit all such metadata. Exact prompts, response maps, usage and raw outputs are retained with the evaluation labels. No GPU or production-service operation occurred.
