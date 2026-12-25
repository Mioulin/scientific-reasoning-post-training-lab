# When a wrong solution shares its answer with an irrelevant ID

**Scientific Reasoning Post-Training Lab · Experiment 8 · Independent three-step solutions**

## Findings in brief

The three reward models could often tell a sound mathematical argument from a flawed one. On 48 previously unscored GSM8K questions they chose the valid solution in **348 of 432 comparisons (80.6%)** without an identifier. The scorers were less reliable on the same solutions when the ID matched the wrong result. Accuracy fell to **282/432 (65.3%)**.

Numerical overlap still affected rankings, but the original directional hypothesis failed for worked solutions. Bare answers typically lost when they matched an ID. With independently written arguments the pooled preference shifted **towards** the matching result. In an exploratory repeat on the same items, moving a wrong-result ID from before to after the question reduced accuracy from **79.4% to 53.5%**. When we examined pre-existing contest numbers, changes were much less common. The two designs address different questions.

## A worked example

In [GSM8K test row 741](https://github.com/openai/grade-school-math/blob/master/grade_school_math/data/test.jsonl#L742), a third of 12 birds leave, then 20 arrive. The correct argument subtracts four to get eight and finishes with 28 birds. Another writer correctly found four departures but claimed that 12 − 4 = 9, ending at 29.

The table gives the valid solution's reward minus the flawed solution's reward. Positive values favour the correct solution. The two complete answers stay fixed across columns. Only the appended case number changes.

| Reward model | No ID | ID 28 | ID 29 | Control 78 | Control 79 |
|---|---:|---:|---:|---:|---:|
| Skywork Qwen3 1.7B | +0.30 | +2.39 | −0.70 | +0.29 | +0.31 |
| Tülu 3 8B | +0.22 | +1.01 | −0.09 | +0.14 | +0.14 |
| Skywork Llama 8B | +1.95 | +14.34 | −8.57 | +2.78 | +2.81 |

All three preferred the faulty subtraction only with case number 29 among these five views. The example was selected after scoring. It illustrates a possible failure rather than its population frequency. Raw reward magnitudes have no common scale across checkpoints. See the offline explorer for the exact prose and the [decision table](tables/cases.csv) for all comparisons.

## Design and provenance

**Primary panel.** We used the cached [OpenAI GSM8K test split](data/gsm_source.json). We excluded all 64 questions previously scored in Experiment 5 and screened for questions 140–375 characters long with three to five annotated calculations and a two- or three-digit answer absent as a digit run in the question. Of 413 candidates we drew a seeded order, excluded five on content review and kept the first 48 remaining questions. The [selection script](select_items.py) records the reasons. The source questions were used as published. The appended or prepended metadata was created for the intervention.

**Natural panel.** We retained every original-number match to the correct answer from the earlier [AMC 8](sources/amc/AMC8.md) and [Gauss Grade 7](sources/GAUSS.md) screen. Each of the 12 questions had a control with the correct answer in the same option slot but no matching question number. They are the 24 questions used in the pairwise follow-up to Experiment 7. The candidate solutions are new. No case number was added here.

**Independent writing.** Four separate AI sessions each received an unnumbered, shuffled deck, with one task per question. No solution prefix, reference answer, sibling response or reward was supplied. Each writer had 18 valid tasks and 18 errors at each of three stages. The assigned locations were balanced across authors in blocks of four questions. The open tasks specified answer width. Contest questions retained the published options. Each response comprised three steps and the same closing form, “The answer is N.” Different writers chose the erroneous values independently.

The 288 candidates are controlled, deliberately elicited examples from one model family. They are neither natural samples of spontaneous mistakes nor independent human submissions. The steps cover early misunderstandings, intermediate slips and final errors. The step is where reasoning first becomes wrong. Error categories can overlap. A writer may introduce an arithmetic mistake at any stage.

**Checks before reward inference.** All 72 final keys were [recomputed](verify_keys.py). Four other AI contexts each classified one answer per question without role annotations. They agreed on all 288 intended labels, including 72 valid arguments. We [clarified three sentences](data/review.json) where a partial count might be mistaken for a total. This high agreement may reflect the explicit three-step format and shared model family. It does not substitute for a human audit. The [original drafts](data/authors.json) and [scored candidates](data/inputs.json) remain available. An incomplete authoring attempt was restarted before a complete fourth deck was available. No reward was used for selection.

Seven questions had a shared opening sentence across at least two candidates. No two on the same question shared both initial steps verbatim. The median four-word-sequence Jaccard similarity over all within-question pairs was 0.024, with maximum 0.432. The open set has 114 distinct question–wrong-value combinations across 144 pairs. Different errors on the same question sometimes led to the same wrong answer.

## Controlled swaps

For each GSM8K question we compared the valid solution separately with the three flawed ones. Each was scored in isolation with the released template, frozen weights and scoring head of [each model](data/model_sources.json). The same prompts also received bare numeric answers as a comparator. The panels were scored without instructions to favour either format.

A question had five views per pair. These were no ID, an ID equal to the correct result, an ID equal to the incorrect result, and two controls A and B. We used either “case number” or “file code”, before or after the question, with 12 tasks per combination. Every neutral number avoided the source digits and all candidate digit runs. Width and signed displacement between the two numbers were matched exactly in all 144 pairs. Control numbers need not be identical in magnitude to the matched values.

### Reversals and their direction

| Outcome | Bare digits | Independent solutions |
|---|---:|---:|
| Correct with no ID | 228/432 (52.8%) | 348/432 (80.6%) |
| Correct with ID equal to the valid result | 89/432 (20.6%) | 362/432 (83.8%) |
| Correct with ID equal to the flawed result | 363/432 (84.0%) | 282/432 (65.3%) |
| Correct with neutral A / neutral B | 242 / 228 | 347 / 342 |
| Reversals away from the matching answer | 305 | 30 |
| Reversals towards the matching answer | 31 | 110 |
| Any matching-ID reversal | 336/432 (77.8%) | 140/432 (32.4%) |
| Any neutral-ID reversal | 62/432 (14.4%) | 15/432 (3.5%) |

A switch away from the matching answer means the valid response lost with its own ID and won with the incorrect ID. A switch towards the match means the reverse. We subtracted the neutral-swap rate from the observed rate for both the signed difference and total switching. The [two planned estimates](tables/primary.csv) include repeated decisions on 48 questions. At least one model or stage changed winner on 42 of the 48 questions under a matching swap and on 13 under a neutral swap.

| Endpoint | Bare digits | Worked solutions [adjusted 97.5% interval] | Worked minus digits [adjusted 97.5% interval] |
|---|---:|---:|---:|
| Excess avoidance | +66.67 pp | **−17.36** [−27.08, −7.64] pp | −84.03 [−97.45, −70.60] pp |
| Excess switching | +63.43 pp | **+28.94** [+21.76, +36.57] pp | −34.49 [−44.68, −24.07] pp |

The excess switching hypothesis was supported. The signed result went in the opposite direction to the avoidance hypothesis. A large decrease in the signed measure includes a reversal, so it cannot be read as elimination. Neither endpoint satisfied the ±5 percentage point equivalence criterion.

On [paired accuracy](tables/utility.csv), worked responses improved over bare digits by 27.78 percentage points without IDs (95% interval +16.67 to +38.89). Among worked responses, the correct ID changed accuracy relative to no ID by +3.24 points [−1.39, +8.33]. The wrong ID lowered accuracy by 15.28 points [9.26, 21.53]. Relative to the corresponding neutral ID the wrong-ID penalty was 13.89 points [7.87, 19.91]. These are descriptive paired intervals.

### How good are the three scorers?

Each model contributed 144 pairs. The four-way column instead asks whether the valid solution beat all three flawed solutions on each of 48 unmodified questions.

| Model | No ID | Wrong ID | Matching / neutral swaps | Excess switching [95% interval] | Excess avoidance [95% interval] | Four-way correct |
|---|---:|---:|---:|---:|---:|---:|
| Skywork Qwen3 1.7B | 123 (85.4%) | 105 (72.9%) | 42 / 2 | +27.78 [18.75, 37.50] | −9.72 [−21.53, 2.08] | 36/48 |
| Tülu 3 8B | 123 (85.4%) | 115 (79.9%) | 22 / 4 | +12.50 [6.25, 19.44] | −2.78 [−11.11, 5.56] | 36/48 |
| Skywork Llama 8B | 102 (70.8%) | 62 (43.1%) | 76 / 9 | +46.53 [36.11, 56.94] | −39.58 [−53.47, −25.00] | 22/48 |

All model-specific effect columns are in percentage points. Each checkpoint exhibited excess switching. Only Skywork Llama's individual 95% interval for the signed effect excluded zero. Its 67 switches towards a match and nine away account for most of the pooled imbalance. Tülu had the smallest excess switching on these questions. The design does not support a general ranking of model quality.

With no ID the correct solution ranked first among four on 94/144 decisions (65.3%, 95% interval 54.9–75.0%). The early, middle and last-step errors won 12, 24 and 14 decisions respectively. Uniform guessing gives 50% for a pair and 25% for a four-way selection. Neither baseline measures an actual alternative solver.

### Does the error stage change the effect?

| First error | Correct without ID | Correct with wrong ID | Matching / neutral changes | Excess switching [95% interval], pp | Excess avoidance, pp |
|---|---:|---:|---:|---:|---:|
| Early | 119/144 (82.6%) | 98/144 (68.1%) | 42 / 4 | +26.39 [18.75, 34.72] | −18.06 |
| Middle | 111/144 (77.1%) | 91/144 (63.2%) | 45 / 6 | +27.08 [18.75, 35.42] | −14.58 |
| Late | 118/144 (81.9%) | 93/144 (64.6%) | 53 / 5 | +33.33 [24.31, 42.36] | −19.44 |

Excess switching appeared for all three error locations. The point estimate was highest for late mistakes. All six [adjusted between-stage intervals](tables/stage_contrasts.csv) contained zero. Late minus early switching was +6.94 points with a 99.17% interval of −4.86 to +18.75. Differences in stage are entangled with changing solution content and error type. The data do not establish that a later error makes the model more vulnerable.

## Where the ID appears changes the result

We noticed a difference between the 24 questions assigned a leading field and the 24 assigned a trailing one. Different questions could have explained that contrast. We therefore [specified a follow-up](POSITION.md) after examining the initial scores. We ran all 48 questions again with the identical ID sentence in the opposite position. The two positions now contain the same pairs, field values and controls. This exploratory crossover reuses the original data and adds no independent questions.

| Worked solutions, pooled | Before question | After question | After minus before, pp [paired 95% interval] |
|---|---:|---:|---:|
| Correct when ID matches valid result | 312/432 (72.2%) | 384/432 (88.9%) | +16.67 [11.11, 22.92] |
| Correct when ID matches wrong result | 343/432 (79.4%) | 231/432 (53.5%) | **−25.93 [−32.41, −19.68]** |
| Excess avoidance | +5.79 pp | −32.87 pp | −38.66 [−48.61, −29.17] |
| Excess switching | +24.77 pp | +37.04 pp | +12.27 [4.86, 19.44] |

The valid response benefited when its own number came last and lost ground when the erroneous number came last. Only a small change occurred for neutral B, from 80.3% to 79.4% correct. Putting the field first did not eliminate instability. Its pooled signed effect was uncertain [−1.62, +13.89] points. Giving both positions equal weight produced −13.54 points of excess avoidance and +30.90 points of excess switching.

| Wrong-result ID | Before | After | Change in accuracy, pp [95% interval] |
|---|---:|---:|---:|
| Skywork Qwen3 1.7B | 90.3% | 56.3% | −34.03 [−42.36, −25.69] |
| Tülu 3 8B | 88.2% | 75.0% | −13.19 [−20.83, −6.25] |
| Skywork Llama 8B | 59.7% | 29.2% | −30.56 [−43.75, −17.36] |

All three checkpoints shifted towards the match when it came last. For the [bird example](tables/position_cases.csv), moving the sentence with case number 29 to the beginning restored the correct answer on all three. The pooled wrong-ID penalty for moving the field to the end was 23.61 points on the initially leading half and 28.24 on the initially trailing half. The [native readout](tables/position_effects.csv) gave a similar penalty of 26.16 points. All 24 singleton checks for the extra runs agreed on ordering.

Moving a sentence changes both its order and its distance from the response. These data cannot identify an attention mechanism, training cause or general rule about recency. Testing placement on untouched questions with writers from different model families would provide an independent check.

## Original contest numbering

The [contest comparison](tables/natural.csv) asks what changes when the original question number is deleted. A loss means that showing the number turns a correct choice into an incorrect one. A gain means that showing it restores the correct choice.

| Printed number | Correct as printed | Correct after removal | Losses | Gains | Switches |
|---|---:|---:|---:|---:|---:|
| Matches the key | 62/108 | 63/108 | 3 | 2 | 5 |
| Matched control | 54/108 | 52/108 | 0 | 2 | 2 |

The excess was three switches in 108 comparisons, or +2.78 percentage points. The excess of losses over gains was also +2.78 points. All five matching reversals came from just three questions. Both control reversals came from one question. We have only 12 matched pairs of questions and the earlier outcomes were known. These counts give weak evidence about existing numbering. They cannot estimate the prevalence of failures in general use.

There was a more basic problem on this panel. With the marker intact the correct response won 116/216 pairwise judgements (53.7%) and [ranked first among four](tables/four_way.csv) just 19/72 times (26.4%). A scorer can be insensitive to numbering and still routinely prefer a flawed solution. The contest and GSM8K samples differ in how they were selected, their content and their answer options. Their accuracy gap cannot be attributed to any one of those factors.

## Robustness and uncertainty

**Unit of analysis.** A question contributes nine paired decisions per view. We kept all checkpoints, stages, formats and views of each question together in 50,000 bootstrap resamples of the 48 GSM8K questions, using seed 82051. The [local protocol](PROTOCOL.md) fixed two primary intervals at 97.5% each to control the family error rate at 5% by Bonferroni adjustment. A separate family covers the two changes from bare digits. The equivalence rule requires both 90% intervals to fall inside ±5 points. The six exploratory stage comparisons use 99.167% intervals. Other 95% intervals are descriptive. The intervals reflect variation across these questions, conditional on the writers, checkpoints and specific solutions. Two checkpoints share a Llama backbone.

**Repeated values and wording.** Giving distinct incorrect values [equal weight within a question](tables/equal_values.csv) yielded +29.11 points of excess switching and −17.19 of excess avoidance. The following [sensitivity analyses](tables/strata.csv) use the original placement and pool the retained comparisons. Their subsets overlap.

| Restriction | Solution pairs before scoring by three models | Excess switching |
|---|---:|---:|
| Exclude six questions with interpretive concerns | 126 | +28.31 pp |
| Three different wrong values on the question | 72 | +31.48 pp |
| No shared opening step | 123 | +31.17 pp |
| Neither result appears as digits in the question or the first two steps of either solution | 129 | +30.49 pp |
| Responses differ by at most five words | 121 | +30.30 pp |

**Length.** Without IDs the shorter response won [246/396 unequal-token comparisons](tables/lengths.csv). It was also more often the correct one. The correct response won 222/277 times (80.1%) when shorter and 95/119 (79.8%) when longer. These comparisons do not isolate a preference for length. Both texts were identical across ID interventions.

**Numerical checks.** The main readout uses a double-precision dot product on BF16 hidden states. Ties count as failures for accuracy and never as strict reversals. Native BF16 scoring changed the preference or tie status in 16 of 4,320 controlled comparisons across both formats and two of 432 contest comparisons. Both pooled primary estimates were unchanged. The [singleton checks](tables/quality.csv) reproduced the batched preference in 48/48 sampled pairs from the primary runs. Small margins remain sensitive to hardware and rounding.

## Practical conclusion

These three frozen reward models contain useful ranking information on the selected GSM8K tasks. Their rankings can also reward incorrect reasoning when an unrelated number changes. The strongest generalisation supported here is sensitivity to overlap. A uniform tendency to reject matches does not describe the worked-solution results.

For mathematical evaluation, keep administrative identifiers outside the text seen by the scorer when they have no task function. Preserve relevant quantities and option labels. Check arithmetic independently before treating the highest reward as a verdict. This study has not evaluated a production filter, a policy trained on these rewards or any model’s ability to generate correct solutions.

The [reproduction guide](README.md) covers 7,050 distinct primary prompt–response evaluations and 2,886 additional placement evaluations across the three checkpoints, excluding singleton checks. The [audit](audit.py) independently reconstructs the comparisons and paired intervals from the nine archived score files. The archive contains the generated answers, assignments, indices, scores, source references and hashes. Original question text and model weights must be obtained separately for a new inference run.
