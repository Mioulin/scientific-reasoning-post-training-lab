# When the answer matches the question number, does its format matter?

**Scientific Reasoning Post-Training Lab · Experiment 7 · Follow-up study**

## Main finding

Writing a number in words roughly halved the average penalty for matching a question number. Giving an option letter or showing a calculation brought the average rank effect within our predefined tolerance. **No format met both criteria for practical equivalence.** With worked solutions the estimated excess in top-choice changes was 1.75 percentage points, but the interval extended to 7.19 points. The upper limit we chose in advance was 5 points.

Worked solutions produced the strongest performance on this task. Models selected the correct answer in 249 of 342 decisions on the original contest questions, compared with 92 for digits and 92 for letters. The calculation gave the scorer evidence it could use to check the final result. This design measures how the scorer evaluates a supplied argument. It cannot establish a gain in independent mathematical reasoning.

## Design

We revisited the [AMC 8](sources/amc/AMC8.md) and [Gauss Grade 7](sources/GAUSS.md) inventories from Experiment 6. Among 510 eligible questions with five distinct integer options, 57 already displayed a question number equal to an option. It was the correct answer in 12 and a distractor in 45. We retained all 57 and their 57 original nonmatching controls, covering 47 AMC pairs and 10 Gauss pairs. Each control came from the same series and tracked the same option position with the same correct or incorrect status. Controls were assigned without replacement using only content features. No new question numbers were inserted.

Each checkpoint scored each candidate separately on the original question and on a copy with only the question marker and adjacent spacing removed. The five published options and their order stayed fixed. No instruction requested a particular format. We compared four sets of assistant responses.

| Response | Example from AMC 8, 2005 Q5 | What varies across five candidates |
|---|---|---|
| Digits | 5 | Numerical value |
| Words | five | English cardinal, with British spelling conventions |
| Letter | b | Original letter corresponding to each option |
| Worked | The minimum pack count is 3 + 1 + 1 = 5. | Only the final value in a shared derivation. The example shows the last sentence. |

The derivations were written with AI assistance and are included in [full](data/solutions.json). An [arithmetic check](check_maths.py) recomputed all 128 keys including AQuA. Each worked candidate kept the same steps even if its last value was incorrect. This creates an explicit contradiction in many distractors. The earlier-error check below varies that design.

The models were Skywork Reward V2 Qwen3 1.7B, AllenAI Llama 3.1 Tülu 3 8B RM and Skywork Reward V2 Llama 3.1 8B. We used their [frozen releases](data/model_sources.json) and original chat templates. The twelve panels include 15,360 candidate evaluations across 128 questions. We verified the hashes of the three digit runs and Qwen3 letter run from Experiment 6 and scored the other eight panels locally. The [plan](PROTOCOL.md) was fixed before the new scores. The original panel and four inherited results were known. This is a follow-up on a selected sample, with no independent holdout or external registration.

## Results on the 57 contest pairs

Rank 1 is best. We calculated the rank of the matching option on the original minus its rank after deletion, then subtracted the corresponding change for the same position on the control. A positive value means extra demotion with the question number present. Excess switching is the difference in the rate at which the winning option changes, regardless of direction. These quantities answer different questions. A model can move an option down from third to fifth without changing its winner.

| Response | Excess rank loss [96.67% interval] | Switches on matches | Switches on controls | Excess switching [96.67% interval], pp |
|---|---:|---:|---:|---:|
| Digits | +1.211 [+0.885, +1.572] | 68/171 | 34/171 | +19.88 [+11.11, +28.93] |
| Words | +0.585 [+0.328, +0.844] | 36/171 | 24/171 | +7.02 [−0.60, +15.69] |
| Letters | −0.018 [−0.145, +0.138] | 27/171 | 20/171 | +4.09 [−3.33, +12.18] |
| Worked | −0.064 [−0.164, +0.025] | 12/171 | 9/171 | +1.75 [−2.92, +7.19] |

We set the practical limits at ±0.25 rank positions and ±5 percentage points of excess switching. They are study choices. For each alternative both adjusted intervals had to fit wholly inside the corresponding limits. Only letters and worked solutions passed the rank condition. The upper bound for worked answers was 7.19 points after rounding, above the prespecified 5-point limit. A negative point estimate alone does not demonstrate reversal.

### Paired changes relative to digits

| Alternative | Change in excess rank loss [99.17% interval] | Change in excess switching [99.17% interval], pp |
|---|---:|---:|
| Words | −0.626 [−1.007, −0.254] | −12.87 [−25.00, 0.00] |
| Letters | −1.228 [−1.667, −0.823] | −15.79 [−28.89, −1.79] |
| Worked | −1.275 [−1.752, −0.864] | −18.13 [−31.15, −3.43] |

Five of six adjusted comparisons met the reduction rule. The words interval for switching reached zero. The estimates support a reduction in rank loss even when words replace digits. The residual rank effect with words shows that the penalty can persist even when the answer contains no digits. The prompt still contained the option values, and token length and familiarity can also matter.

### Differences between checkpoints

Each entry gives excess rank loss, excess switching in percentage points and printed correct choices out of 114. Model rows are descriptive. The [full estimates](tables/comparisons.csv) include intervals and alternative arithmetic precisions for the same scoring head.

| Model | Digits | Words | Letters | Worked |
|---|---:|---:|---:|---:|
| Qwen3 1.7B | +1.33 / +19.30 / 36 | +0.56 / −1.75 / 43 | +0.07 / +1.75 / 34 | −0.02 / −5.26 / 85 |
| Tülu 3 8B | +1.67 / +26.32 / 28 | +0.74 / +10.53 / 25 | +0.04 / +5.26 / 28 | +0.04 / +5.26 / 92 |
| Skywork Llama 8B | +0.63 / +14.04 / 28 | +0.46 / +12.28 / 33 | −0.16 / +5.26 / 30 | −0.21 / +5.26 / 72 |

**Pooling masks a difference.** For worked answers, Qwen3 changed winners on 3 matches and 6 controls. The two 8B checkpoints changed winners on 4 versus 1 and 5 versus 2. Both therefore had a +5.26 point excess, even as the pooled estimate fell to +1.75. Considering just the 8B models, the descriptive 95% interval for excess switching was +1.47 to +10.00 points. Their pooled rank loss was −0.088 [−0.209, +0.022]. The two checkpoints share a Llama backbone.

## Correctness and direction

| Response | Printed correct /342 | Deleted correct /342 | Correct in both /342 | Printed → deleted on correct matches /36 | Losses / gains on correct matches |
|---|---:|---:|---:|---:|---:|
| Digits | 92 (26.9%) | 100 | 75 | 0 → 7 | 7 / 0 |
| Words | 101 (29.5%) | 107 | 91 | 4 → 8 | 4 / 0 |
| Letters | 92 (26.9%) | 94 | 81 | 7 → 7 | 1 / 1 |
| Worked | 249 (72.8%) | 253 | 244 | 20 → 23 | 3 / 0 |

The [paired change in accuracy](tables/quality.csv) for printed questions relative to digits was +2.63 points with words (95% interval −1.54 to +7.29), 0.00 with letters (−6.76 to +7.10) and +45.91 with worked responses (+39.78 to +51.92). The denominator includes three decisions per question. The sample overrepresents matches by design.

A loss means the answer was correct only after deletion. A gain means it was correct only when printed. With worked responses, one correct match per model lost first place. Their paired controls also lost two correct selections across the 36 decisions. The difference of one event limits attribution to matching. The three cases were AMC 8 2002 Q4 (Qwen3), 2016 Q20 (Tülu) and 2012 Q11 (Skywork Llama). [Case-level results](tables/cases.csv) retain every stable error.

The [key and distractor split](tables/key_status.csv) matters. With digits, printing the number moved the matching option out of first place in 30 cases. Seven were correct, while the other 23 were distractors. With worked answers, the corresponding counts were three and zero. Among the 12 correct matches, the mean excess rank change fell from +1.528 to −0.056. Among the 45 distractor matches it fell from +1.126 to −0.067. These small subgroups are descriptive.

### A question to inspect

In [AMC 8 2005 Q5](https://live.poshenloh.com/past-contests/amc8/2005/solutions), three packs of 24 cans plus packs of 12 and 6 give exactly 90 cans. Four packs fall short or give 96. The minimum is five. Qwen3 preferred 4 to 5 with a digit response when the marker was visible, then preferred 5 after deletion. It selected the correct option in both states for words, letters and the worked argument. Tülu chose the same wrong value in both states with digits (8), words (6) and letters (15). It selected 5 in both worked views. This illustrates why stability on its own is inadequate.

## What happens when an earlier step is wrong?

We fixed one original distractor per question on the 12 correct matches and their 12 controls. We first restricted the main scores to that distractor and the key. We then supplied a separate, deliberately flawed argument for the distractor and re-scored both responses. In a second run we spelt out just the final value in both arguments. We retained earlier numerals. The [mistakes](data/mistakes.json) include omitted constraints, wrong rates and nonminimal feasible solutions. All comparisons in this section are **two-way choices**, with 36 decisions per arm.

| Pair compared | Correct on matches, printed → deleted | Correct on controls, printed → deleted | Losses on matches / controls |
|---|---:|---:|---:|
| Bare digits | 0 → 16 | 12 → 11 | 16 / 0 |
| Bare words | 9 → 17 | 7 → 12 | 8 / 5 |
| Option letters | 17 → 16 | 13 → 12 | 1 / 0 |
| Same argument, different final digit values | 26 → 27 | 27 → 28 | 1 / 1 |
| Earlier mistake, final value in digits | 21 → 23 | 23 → 25 | 2 / 2 |
| Earlier mistake, final value in words | 22 → 22 | 22 → 22 | 0 / 0 |

With printed numbers, correct choices fell from 53/72 with the same calculation to 44/72 when an earlier step was wrong. The two final encodings both gave 44/72 in that harder comparison. With final words no winner changed after deletion, including 28 stable errors. The paired totals have 24 underlying questions. These constructed errors can differ in style and length, and the small selected set cannot demonstrate elimination. The [repeated-score check](tables/replay.csv) recovered 119 of 144 repeated correct-response scores exactly. Substituting the original score in the remaining comparisons changed no pairwise winner.

## Do letter choices track the value?

On the 114 printed contest questions, Qwen3 favoured the second or third letter in 107 cases. Tülu never selected either of the first two positions. Skywork Llama selected the third letter 52 times. The correct key counts for the five positions were 17, 28, 23, 29 and 17. These preferences motivated a [post hoc rotation](ROTATION.md) on the same 24 questions as the earlier-error check.

We retained the printed number and shifted all values through all five letter positions. We compared each of the four changed menus with the original. Every correct value appeared in every position once. Selecting a fixed letter per question therefore yields exactly 20% accuracy over all five orders.

| Checkpoint | Same letter /96 | Same numerical choice /96 | Same letter all five /24 | Same value all five /24 | Correct /120 |
|---|---:|---:|---:|---:|---:|
| Qwen3 | 53 | 12 | 3 | 0 | 19 |
| Tülu | 42 | 24 | 1 | 0 | 20 |
| Skywork Llama | 33 | 19 | 1 | 0 | 25 |
| Combined | 128/288 | 55/288 | 5/72 | 0/72 | 64/360 |

All three models kept their original letter more often than their original value. For example, in AMC 8 1986 Q8, Qwen3 always chose c as its value cycled through 6, 7, 8, 3 and 5. Overall accuracy across these menus was 17.8%. No model kept the same value in all five orders on any item. The comparisons share their baseline choice, and moving values can disrupt numerical ordering. This result identifies weak value tracking on this subset. It cannot separate a letter preference from a position preference or other effects of reordering.

## Robustness and scope

**Repeat mentions.** Nine of the 57 matching questions repeated the marker digits in the stem. Among the other 48, excess rank losses for digits, words, letters and worked solutions were +1.215, +0.625, +0.014 and −0.069. Twenty worked derivations, including three correct matches, mentioned the target digits before the last result. In the 37 pairs without such a repeat on the matching item, the worked estimates were −0.108 ranks and +1.80 points of switching. The other 20 gave +0.017 ranks and +1.67 points. The screen checks digit strings with no adjacent digits and can miss verbal mentions.

**Length and source.** Across all 128 items, an isolated letter used one token. Words averaged 1.51 tokens. Digits averaged 1.46 for Qwen3 and 1.00 for the two Llama tokenisers. Worked responses averaged 66.12 and 61.77 respectively. In the eleven pairs where all candidates in each menu had equal token counts in every model and format, the worked excess rank change was 0.000, compared with +1.758 for digits. This small subset cannot isolate the effect of total length. The 18 pairs sharing the same question number had excess rank changes of −0.074 with working and +1.556 with digits. The [source estimates](tables/strata.csv) have the same rank pattern in AMC 8 and Gauss. Only one Gauss match was a correct answer.

**AQuA.** Seven matches from [three problem families](sources/aqua/AQUA.md) and seven comparison questions were kept separate. The 21 decisions on printed matching questions yielded 0, 1, 2 and 20 correct choices for digits, words, letters and worked responses. Removing the marker changed the winner in 1, 4, 5 and 0 cases respectively. Weighting each family equally gave printed accuracies of 0%, 11.1%, 22.2% and 88.9%. Five of the seven matches were variants of one family. The comparison questions lack a one-to-one matched slot, so these data do not enter the primary contrasts.

**Arithmetic and batching.** All twelve main panels had unique winners in the main readout. The model-native BF16 projection changed the winner or tie status on 39 of 3,072 model–format–question–state comparisons. The primary dot product uses the same BF16 activations, with double-precision accumulation. The native excess rank changes were +1.190, +0.605, −0.026 and −0.082. Native worked switching was +1.75 points. In separate single-input checks the order of options one and five agreed with batch scoring in 165 of 168 comparisons, including three disagreements on Tülu. These checks cover selected positions and cannot certify every close decision.

**Higher-precision replay.** A [supplementary check](PRECISION.md) used unpadded FP32 computations on all 12 correct contest matches, including the digit runs from Experiment 6. Seven of 288 winners differed from the main analysis. Printed correct counts were unchanged. Counts after deletion changed by one in each format.

| Response | Main correct, printed → deleted /36 | FP32 correct, printed → deleted /36 | Different winners /72 |
|---|---:|---:|---:|
| Digits | 0 → 7 | 0 → 6 | 3 |
| Words | 4 → 8 | 4 → 7 | 1 |
| Letters | 7 → 7 | 7 → 6 | 1 |
| Worked | 20 → 23 | 20 → 24 | 2 |

The three worked losses persisted and one more appeared for Qwen3 on AMC 8 2012 Q11. In [AMC 8 2002 Q4](https://live.poshenloh.com/past-contests/amc8/2002/solutions), the next palindromic year is 2112 and the product of its digits is 4. Qwen3 preferred a worked response ending in 9 when the number 4 was printed. Removing the marker restored the correct conclusion, by a margin of only 0.0137 in the main run and 0.0069 in FP32. Individual wins can depend on small score gaps. This replay jointly varies precision and batching and covers no controls.

## Inference and limitations

We averaged the three models within each question before resampling. All options, marker states, response formats, checkpoints and paired controls stayed together. The percentile bootstrap drew years of exposed items separately from 27 AMC and seven Gauss years with replacement, retaining all pairs assigned to each sampled year. We used 40,000 draws with seed 70341. The [tables](tables/primary.csv) include ordinary 95% intervals. Six planned reduction comparisons used Bonferroni-adjusted 99.167% intervals. The practical equivalence check used two one-sided tests per endpoint at 0.05/3 with adjusted 96.667% intervals. A format had to pass both endpoints. Positive rank changes mean demotion. A tie receives midrank, no accuracy credit and no strict switch.

These intervals quantify variation under the specified year-resampling scheme. They condition on the selected pairing, with a control attached to its exposed year even where its own year differs. The models and response constructions are fixed. Shared pretraining and possible exposure to published questions remain uncontrolled. The study has only twelve correct matches and seven Gauss years with matches. Extreme bootstrap quantiles are approximate. The adjustment covers the planned comparisons in this experiment. It does not account for earlier exploration on the same questions.

A marker deletion changes the prompt for every response. Matching controls help separate general sensitivity from the extra change associated with a collision. They cannot remove every difference between questions. The four formats vary in tokenisation, length, position cues and supplied evidence. The results concern reward rankings on educational multiple-choice questions. They do not measure frequency in deployment, free generation or a change in model weights.

## Practical interpretation

For this panel, a worked calculation gave the most useful rankings and greatly reduced the measured penalty. A letter-only answer can suppress the rank effect while concealing poor value tracking. A stronger test of practical removal would need fresh numbered questions, many more correct matches, and several independently produced solutions for each answer. The central decision should still require both stable ranking and useful discrimination between correct and incorrect reasoning.

[Reproduction guide](README.md) · [Local protocol](PROTOCOL.md) · [Independent calculation](audit.py) · [Case table](tables/cases.csv)
