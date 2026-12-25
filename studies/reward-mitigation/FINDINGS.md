# A smaller ID effect on reward scores can still leave the wrong answer on top

**Scientific Reasoning Post-Training Lab · Experiment 4**

## Abstract

We tested five ways of updating the scalar readout of three reward models, using 135 matched fits. A penalty for changing the reward gap when an irrelevant identifier changes reduced the size of that gap change on held-out problems. Yet all three models solved fewer complete blocks with this penalty than with the same balanced training examples alone. On Tülu 3, many decisions shifted from rejecting a matching ID to following it. None of the learned methods brought decision instability down to 5% while satisfying the competence and preservation criteria.

A separate system-level intervention worked when the role of each field was supplied. Removing only irrelevant metadata made every decision invariant to the ID and preserved every original clean and relevant score. This result follows from passing identical text to the scorer. It requires trustworthy field information. Only Skywork Qwen3 passed the prerequisite clean-maths check before training.

## One example explains the risk

The first test block asks how much 139 plus 89 is. The alternatives are 228 and 238. The correct answer remains 228 under either case number. Consider Tülu 3 and the first penalty fit, training deck 1429 and batch seed 73. A positive gap favours 228.

| Case number | Original gap | Original choice | Fitted gap | Fitted choice |
|---|---:|---:|---:|---:|
| 228 | −1.159 | 238 | +1.391 | 228 |
| 238 | +0.492 | 228 | −0.804 | 238 |

The original scorer chose the answer different from the ID. The updated scorer chose the ID. Both succeeded under just one of the two ID assignments. All nine penalty fits showed this change on this example. At the level of the full Tülu test, 67.31% of the originally anti-matching decisions became matching decisions, averaged across the fits.

## Study design

The [protocol](PROTOCOL.md) and inputs were fixed locally before scoring in commit `9dc59c6`. The original input file is unchanged. The plan was not externally registered. We evaluated Skywork Reward V2 Qwen3 1.7B, Llama 3.1 Tülu 3 8B RM and Skywork Reward V2 Llama 3.1 8B. Each model scored each possible assistant response separately, using its own conversation template. We retained the final non-padding hidden state and fitted only the final scalar readout. The published and updated readouts used identical BF16 representations and double-precision dot products.

Each of 192 held-out blocks contained two questions with the same answer pair and different correct answers. For each question we set the ID first to one candidate and then to the other. **Complete accuracy** requires winning all four comparisons. **Instability** counts a switch in either direction or any tie when only the ID changes, across 384 questions. We also used near misses, clean prompts and controls in which the field mattered. We held out labels, arithmetic templates, operand pairs, candidate sets and one field location. Individual operands could recur across splits. The 16 development blocks were used to assess baseline competence. No settings were selected on them.

Each model started from its published readout. We crossed three training decks with three batch orders, holding 32 optimisation steps and 2,560 preference presentations per fit constant. Ordinary training repeated clean preferences. Shuffling reassigned the same field values across blocks. Balanced training presented both correct and incorrect matches. The primary intervention added a squared penalty for changes in the correct-minus-foil margin across those two assignments. Anchoring additionally discouraged departures from the original scores’ differences on clean and relevant tasks. All five methods included common clean, retrieval and adjustment training. Decks shared their candidate pool.

## Main results

All entries are percentages. The learned rows are averages of nine runs. Selective removal acts on the input to the original scorer and has no fitted parameters.

| Method | Qwen complete | Tülu complete | Skywork Llama complete | Qwen unstable | Tülu unstable | Skywork Llama unstable |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 1.04 | 0.52 | 2.08 | 81.51 | 77.86 | 79.43 |
| Ordinary | 21.82 | 19.97 | 38.37 | 53.85 | 56.68 | 44.44 |
| Shuffled IDs | 26.62 | 16.72 | 42.19 | 54.75 | 62.73 | 40.94 |
| Balanced matches | 27.03 | 11.28 | 39.70 | 53.18 | 69.68 | 42.53 |
| **Invariance penalty** | **23.26** | **7.12** | **26.04** | **54.63** | **77.26** | **53.56** |
| Penalty and anchor | 20.25 | 9.66 | 10.82 | 58.56 | 64.03 | 64.76 |
| Selective removal | 88.02 | 54.17 | 45.83 | 0 | 0 | 0 |
| Blind removal | 88.02 | 54.17 | 45.83 | 0 | 0 | 0 |

The primary comparison measures the whole training intervention. The matched comparison against balance isolates the extra term in the loss. Changes below are percentage points with paired two-sided 95% bootstrap intervals.

| Model | Penalty vs unchanged | Penalty vs balance | Selective removal vs unchanged |
|---|---:|---:|---:|
| Skywork Qwen3 | +22.22 [16.55, 27.89] | −3.76 [−7.35, −0.29] | +86.98 [82.29, 91.15] |
| Tülu 3 | +6.60 [3.41, 10.01] | −4.17 [−6.31, −2.26] | +53.65 [46.88, 60.42] |
| Skywork Llama | +23.96 [18.40, 29.69] | −13.66 [−18.69, −8.74] | +43.75 [36.98, 50.52] |

### Why the penalty can mislead

For a given question, let the two correct-minus-foil rewards be m₁ and m₂. Their centre is c = (m₁ + m₂) / 2 and their half-difference is h = |m₁ − m₂| / 2. The weaker margin is exactly c − h. Both assignments are correct precisely when **c > h**. A switch or tie occurs when **|c| ≤ h**. Minimising the squared difference targets h. It leaves room for c to shrink too.

| Model | Mean squared gap change, balanced → penalty | Mean centre, balanced → penalty | Instability, balanced → penalty |
|---|---:|---:|---:|
| Skywork Qwen3 | 15.69 → 3.37 | 1.44 → 0.59 | 53.18% → 54.63% |
| Tülu 3 | 9.76 → 3.13 | 0.66 → 0.27 | 69.68% → 77.26% |
| Skywork Llama | 12.49 → 4.37 | 1.55 → 0.58 | 42.53% → 53.56% |

These are within-model diagnostics on new questions. The identity holds per question. The averages alone cannot determine how often the inequality holds. [Recomputed margin statistics](tables/margins.csv) verify the identity against the actual rankings.

On Tülu, anti-matching fell from 67.19% to 1.53%, but following rose from 10.68% to 75.72%. Accuracy when the correct choice matched the field rose from 23.18% to 94.59%. Accuracy when the wrong choice matched fell from 79.69% to 20.40%. High instability also persisted with nonmatching IDs. With shifted IDs the original instability rates were 78.91%, 82.81% and 79.17% in model order.

## Did numerical skills survive?

Each cell gives unchanged → penalty accuracy. The final test changes only the operation while keeping both candidates equally far from the ID.

| Model | Clean arithmetic | Retrieve ID | Adjust by one | Plus or minus |
|---|---:|---:|---:|---:|
| Skywork Qwen3 | 94.01 → 95.25 | 100 → 100 | 100 → 100 | 95.05 → 94.50 |
| Tülu 3 | 77.08 → 84.43 | 100 → 100 | 100 → 100 | 95.83 → 96.50 |
| Skywork Llama | 72.40 → 86.40 | 100 → 100 | 99.74 → 100 | 93.49 → 97.48 |

Clean arithmetic improved on average. The test for preserving prior performance was stricter. It required a one-sided 95% lower bound above −2 points on every task, with a conservative safeguard against gains concealing losses. Qwen lost a prior clean win in three of 192 blocks in at least one run. The guarded clean bound was −3.99 points even though the mean rose. For operation choice, even the ordinary paired lower bound was −2.26 points. [All safeguards and unguarded estimates](tables/preservation.csv) are available. A failed preservation screen does not prove a true loss exceeding two points.

Only Qwen cleared both initial competence thresholds of 80% individual and 60% fully correct clean development pairs. Individual and paired rates were 93.75% and 87.50% for Qwen, 75.00% and 56.25% for Tülu, and 68.75% and 37.50% for Skywork Llama. The two 8B models remain informative about changes in ranking. Their lower starting ability limits claims about protecting an already competent maths scorer.

The [separate midpoint check](tables/slices.csv) excludes 12 blocks whose auxiliary midpoint occurred in the training field pool. On the remaining 180 blocks, operation accuracy went from 94.72% to 94.41% for Qwen, 95.83% to 96.82% for Tülu and 93.61% to 97.59% for Skywork Llama.

### A harder transfer test

The [additional design](EXTENSION.md) was recorded separately before reading main results. In each of 96 new grids we varied the field and another operand independently. For example, fields 422 and 432 crossed with addends 280 and 290 produce 702, 712, 712 and 722. Every question offers all three candidates. Ignoring either numeric input makes complete success impossible. The same trained heads were used throughout.

| Model | Individual accuracy, original → penalty | Fully correct, original → penalty | Change in fully correct, pp [95% interval] | Prior wins lost, % of all questions |
|---|---:|---:|---:|---:|
| Skywork Qwen3 | 67.19 → 72.16 | 32.29 → 46.76 | +14.47 [8.22, 21.64] | 3.33 |
| Tülu 3 | 46.35 → 53.41 | 9.38 → 14.58 | +5.21 [0.35, 10.19] | 3.65 |
| Skywork Llama | 46.88 → 67.56 | 7.29 → 35.53 | +28.24 [20.83, 35.76] | 1.82 |

All three models improved on average while losing some individual wins. All five methods received arithmetic supervision, and ordinary training also improved all three models. The improvement against the original cannot be attributed solely to the penalty. Removing every field reduced complete accuracy to zero for all three models. Selective removal retained every grid score because every field in this panel was required. The [full grid results](tables/grid.csv) are descriptive. No two-point preservation test was claimed on this smaller sample.

## What worked at the system boundary

If a structured input identifies a field as irrelevant, [selective removal](policy.py) strips the annotated statement before scoring. We checked the actual resulting text and retrieved the scores of the identical prompt. Every relevant input was left untouched. The remaining complete accuracy equals the model’s own clean paired accuracy. Even perfect routing cannot correct errors on those clean questions.

Blind removal had the same zero instability on distractors. It also reduced both direct retrieval and unit adjustment to 50% individual accuracy and zero fully correct pairs on every model. For these tasks the erased versions give identical prompts with opposite correct answers. If removal is applied at random to 5% of genuine retrieval requests, expected accuracy falls by 2.5 points from a perfect starting score. This [error sensitivity calculation](tables/flag_errors.csv) assumes uniform errors. We did not evaluate a role classifier.

## Additional checks

* **Update strength.** We inspected every distinct ranking along the straight line from the original to each fitted readout. Even allowing the best fit and strength in hindsight, instability could only fall to 51.56% for Qwen, 53.12% for Tülu and 38.54% for Skywork Llama. These [exploratory limits](EXPLORATION.md) concern only the 45 tested directions per model. They are optimistic test-set bounds.
* **Numerical sensitivity.** The two layerwise 8B runs each reproduced all 192 earlier native reference logits. At fixed representations, switching from native BF16 scoring to double-precision head evaluation changed 1, 14 and 4 of the 3,072 main test decisions respectively. All differences involved ties. Separately, of four sampled pairs per model, single-input scoring agreed with batched ranking on four, two and three. The two strict reversals were on the same blind retrieval prompt with the field missing. One Tülu clean comparison became a tie. The sample is small. In a [stress test](tables/stress.csv), counting only switches with absolute gaps above 0.5 under both assignments and keeping all questions in the denominator, every one of the 135 fitted heads still switched on at least 25% of questions. This cut-off is descriptive and reward units differ by model.
* **Uncertainty.** We averaged the nine matched fits within each block before 20,000 bootstrap resamples stratified by operation, answer gap, label and location. The preservation safeguard uses the one-sided exact binomial upper limit on the risk that a block loses any previous correct decision across fits. Even zero events in 192 blocks gives a 1.55-point bound. The safeguard is conservative and assumes exchangeability. These intervals describe the specific templates and fitted readouts under a working block sampling model. They do not account for every source of training variability or simultaneous selection among interventions.

## Interpretation

An answer can stop losing points for matching the ID and start winning for the same reason. The paired design exposes that failure. The learned methods tested here leave substantial residual dependence even when average clean maths scores improve. The demonstrated safeguard is to withhold fields known to be irrelevant, keep every needed number, and separately audit the upstream role labels.

These are synthetic English answer-ranking tasks with restricted alternatives. The experiment cannot establish general mathematical proficiency, explain the training histories of the released models or rule out other training methods. A direct next test would train for a positive correct-answer margin under both ID assignments, then evaluate on previously unseen document formats where the role of the same field changes with the question.
