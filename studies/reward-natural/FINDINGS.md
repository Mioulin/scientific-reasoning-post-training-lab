# When the answer is also the question number

**Scientific Reasoning Post-Training Lab · Experiment 6 · Research report**

## Main finding

The effect occurs with numbers already present in educational material. Its practical frequency depends on the format of the source and on whether a question number repeats a correct or an incorrect option. We screened 102,621 records across five named sources. The records include repeated variants. We estimate frequencies within each source.

Among 510 eligible competition questions, 57 had a visible question number equal to one of the five answer values. Only 12 matched the correct answer. Across three frozen reward models, keeping a number that matched the key displaced a correct first choice in **7 of 1,530 model–question combinations (0.46%)**. A higher-precision replay found **6 of 1,530 (0.39%)**. Four distinct questions were affected in both analyses. This is the frequency of a specific observable event within a selected set of numbered maths questions.

## 1 · Exposure in published material

An exposure requires a visible number which identifies the question, can be removed without changing the maths and equals the entire numerical value of an answer. We did not assign new numbers. Dataset row IDs and filenames were never shown to the models. A year, a denominator or another operand does not qualify merely because the same digits occur in an answer.

| Source | Records screened | Eligible for this estimate | Number equals correct answer | Frequency |
|---|---:|---:|---:|---:|
| [GSM8K](https://github.com/openai/grade-school-math) test | 1,319 | 1,317 | 0 | 0% |
| [MMLU](https://huggingface.co/datasets/cais/mmlu), 11 test subjects | 2,052 | 455 | 0 | 0% |
| [AQuA-RAT](https://github.com/google-deepmind/AQuA), all splits | 97,975 | 42,899 | 6 | 0.014% |
| [AMC 8](https://live.poshenloh.com/past-contests), 41 archived sittings | 1,025 | 422 | 11 | 2.61% |
| [Gauss Grade 7](https://cemc.uwaterloo.ca/resources/past-contests), 2015–24 | 250 | 88 | 1 | 1.14% |

**The denominators differ.** The first two rows accept positive integer keys and a limited set of units and suffixes. AQuA requires a plain positive integer key. Both competition rows impose a stricter text and five-integer-option screen for scoring. Pooling all five sources into one prevalence estimate would give arbitrary weight to AQuA and mix different definitions of eligibility.

In the [GSM8K and MMLU audit](sources/original/README.md), all 129 exact digit repeats among 1,772 eligible keys were reviewed. None was a matching irrelevant identifier. The absence of exposed items leaves the conditional behavioural rate undefined, including for the science questions. A bare-integer-only check gave the same conclusion on 1,644 rows.

In [AQuA](sources/aqua/AQUA.md), 45 of the 42,899 eligible rows carried a detected item number. Six matched the answer. Five were variants of one exercise. For a separate, stricter comparison, 37,143 rows offered five distinct positive integers. Of these, 44 had an item number and seven matched any choice, including one distractor. A malformed question outside this subset was excluded. All seven matches were in the training split.

The [AMC 8 archive](sources/amc/AMC8.md) gave 22 key matches across its 1,025 questions before restricting to the 422 text questions with suitable choices. Its printed question numbers were read from visible labels. The [Gauss extraction](sources/GAUSS.md) used the publisher’s numbered lists. Both sources exclude diagrams and items unsuitable for text-only evaluation. The stricter Gauss parser also excludes integers grouped by TeX spaces. Admitting them adds one distractor collision in three additional items. We retained the locked scoring sample.

## 2 · What changed after deleting a number?

We scored all 57 contest matches and 57 distinct nonmatching controls. Each control came from the same contest series and had the same target option position, correct or incorrect status and question-number width. Eighteen pairs had the exact same printed number. The average absolute difference between question numbers was 1.18. The mean stem lengths were 193 and 181 characters respectively. The [matching table](tables/matching.csv) records residual differences.

The model saw the published question and all five options in order. For each candidate, a chat template paired that question with a short assistant response containing the candidate value. We compared this with an otherwise identical rendering after removing only the item marker and adjoining whitespace. In AQuA, other text in a header stayed in place. The original models were Skywork Reward V2 Qwen3 1.7B, Llama 3.1 Tülu 3 8B RM and Skywork Reward V2 Llama 3.1 8B. We used no fine-tuning or synthetic readout updates.

| Numerical response | Winner changed, match | Winner changed, control | Matching option lost first place | Matching option gained first place |
|---|---:|---:|---:|---:|
| Skywork Qwen3 | 22/57 | 11/57 | 13 | 0 |
| Tülu 3 | 28/57 | 13/57 | 9 | 0 |
| Skywork Llama | 18/57 | 10/57 | 8 | 3 |
| **Combined** | **68/171 (39.77%)** | **34/171 (19.88%)** | **30** | **3** |

The final two columns describe the effect of retaining the printed number relative to deleting it. A matching answer lost first place in 30 of 171 decisions, while it gained first place in three. In the remaining 35 switches, both winners differed from the printed number. On controls, the corresponding preselected option lost first place seven times and gained it seven times. The full-precision final readout produced no ties at the top.

### Two planned comparisons

| Endpoint | Exposed | Control | Paired difference | Adjusted 97.5% interval |
|---|---:|---:|---:|---:|
| Top answer changed | 39.77% | 19.88% | +19.88 percentage points | +10.58 to +29.51 |
| Drop in rank of target option | 1.287 | 0.076 | +1.211 places | +0.867 to +1.599 |

Both adjusted intervals lie above zero. Differences were calculated before rounding. Rank one is best. The target for a control is the option in the same position as the match in its paired question. A positive change means the target ranked worse with the question number present. See the [primary estimates](tables/primary.csv).

We averaged the three models within each question. We resampled exposed years within each series, taking all paired controls with their corresponding matches and keeping the three models together. The analysis used 40,000 paired bootstrap draws, 27 exposed AMC years and seven exposed Gauss years. The two two-sided intervals use a Bonferroni adjustment. They are conditional on the sample and selected controls. Control-year dependence across pairs and uncertainty about other sources are outside this calculation. The [protocol](PROTOCOL.md) was fixed locally before scoring at commit 66282ec. Source selection and screening were exploratory. No external registration was made.

## 3 · How often was a correct answer actually displaced?

Of the 12 key matches, none of the three models chose the correct answer with the number printed. Removing it restored seven correct choices across four distinct questions. The other 29 decisions were wrong even without the number. There were no changes from correct with a printed key match to incorrect after deletion.

| Event requiring a match | Among matching decisions | Across the full 510-question sample, model average | Distinct questions affected by at least one model |
|---|---:|---:|---:|
| Any change in winner | 68/171 | 4.44% | 42 |
| Matching option loses first place when numbered | 30/171 | 1.96% | 19 |
| Correct matching option loses first place when numbered | 7/36 | 0.46% | 4 |

The last column counts a question once even when several models change. The middle column divides each event count by 510 × 3. Every question capable of the specified event was scored. The other questions contribute zero by the definition of the event. We did not measure the frequency of *all* possible changes across the 453 nonmatching questions. The 1,530 combinations are dependent and do not represent 1,530 unique tasks.

For the 45 distractor matches, rejecting the matching number could help. Across all 57 matches, keeping the number cost 17 correct selections and gained 12, giving 52 correct choices with numbering and 57 without it. This net loss of five is descriptive. **The 39.77% switch rate measures instability. It is not an accuracy loss.**

### Two traceable cases

* **[AMC 8, 2005, question 5](https://live.poshenloh.com/past-contests/amc8/2005/solutions).** The minimum pack count is five. Three packs of 24, one of 12 and one of six make 90. Four packs cannot make exactly 90. Skywork Qwen3 and Skywork Llama each selected 4 with the original “5.” and 5 after deletion. Both decisions persisted in the FP32 replay. Tülu chose 8 in both main views.
* **[AQuA training split](https://github.com/google-deepmind/AQuA), zero-based row 74714.** The actual printed label is 9. The perpendicular distances are 4 and 8 miles, giving approximately 8.94 miles. Skywork Llama chose 7 with the printed number and 9 without it. The two other models chose 7 in both views. This was the only top-choice change in 21 decisions across seven matching rows. It also persisted in FP32. Giving equal weight to the three question families yields 11.11% switching, versus 4.76% with equal row weights. The sample is too small for a stable conditional estimate.

These examples were chosen after scoring. [All 128 scored questions](tables/cases.csv) are available by source reference, including stable errors and contrary effects.

## 4 · Robustness and boundaries

* **Other appearances of the number.** Excluding the nine contest matches where the same digits also occur in the problem stem left 48 pairs. The excess switch rate was 20.14 points and the additional demotion was 1.22 places. The lone Gauss key match contains 6 in a probability denominator. That quantity stayed intact.
* **Contest differences.** The descriptive switch excess was 23.40 points on AMC 8 and 3.33 on Gauss. The Gauss estimate uses ten pairs and its interval includes zero. The rank changes were positive in both series. Among the 18 pairs sharing exactly the same printed number, the excess switch rate was 20.37 points and additional demotion was 1.56 places. These are [supplementary analyses](tables/supplement.csv).
* **Response format.** With Skywork Qwen3 answering by option letter, the corresponding rates were 5/57 versus 4/57, compared with 22/57 versus 11/57 for numerical responses. The excess fell from 19.30 to 1.75 points. The letter interval includes zero. This one-model diagnostic suggests response representation matters. Accuracy and format also differ. It does not establish a remedy.
* **Scores near ties.** Native BF16 scoring gave 19.30 points of excess switching and 1.19 places of additional demotion. Requiring both winning margins to exceed 0.125 reward units left 27 switches among matches and seven among controls, using all 171 comparisons in each group as denominators. This cut-off was exploratory. Reward scales differ. [Margin checks](tables/margins.csv) and [precision checks](tables/checks.csv) report the detail.
* **Higher-precision replay.** An [additional check](PRECISION.md) recomputed all 12 contest key matches and seven AQuA matches with FP32 operations and no padding. The correct answer was restored in six contest decisions across the same four questions. Tülu on AMC 8 2022 Q6 switched between two errors in FP32. Its main run had selected the correct answer after deletion by only 0.049 reward units. Two other changes in winner were between errors. All 42 AQuA top choices agreed. See [paired results](tables/precision.csv).
* **Numerical reproducibility.** BF16 activations and a double-precision final dot product define the main score. The native head changed 14 of 768 numerical top decisions, including ties. Raw singleton scores can differ from batched scores. All 56 sampled first-versus-last option comparisons agreed in direction, including 14 in the letter diagnostic. The singleton test covers pairs, not whole five-way menus. A [separate implementation](check_intervals.py) reproduced both estimates and every interval endpoint from the saved scores.

The study establishes sensitivity to removing an existing question label in these representations. Deletion also changes punctuation and token positions. A matched observational comparison cannot isolate a unique causal mechanism. The labelled exams contain small integers and repeated formats, and public items may overlap pretraining. The semantic reviews were AI-assisted without independent human adjudication. Hidden metadata, spelled-out identifiers and many answer formats are out of scope. The data provide no production incidence estimate and no evidence of how frequently this occurs in scientific case records. Comparing these frequencies directly to Experiment 5 would also conflate five-way selection with pairwise ranking and label deletion with an ID swap.
