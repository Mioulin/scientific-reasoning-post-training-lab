# Which number does a reward model follow?

**A controlled study of numerical preferences, irrelevant identifiers and generalization**

A small reward model selected the right number on every unmodified lookup question while ranking arithmetic answers near chance. We trained nine Qwen reward models with three different ways of constructing wrong answers. The planned intervention failed to improve arithmetic ranking. In a separate test, **every model followed an irrelevant record ID on every one of 256 arithmetic questions** when the ID matched one of two candidates. Six additional fits tested whether training with deliberately misleading matches could reduce this behavior on fresh examples.

[Original plan](protocol.md) · [ID experiment](tag_protocol.md) · [Extra baselines](baseline_protocol.md) · [Transfer plan](transfer_protocol.md) · [Reproduction](../../docs/reproduce_pairs.md) · [Related work](../../docs/related_work.md)

## One example

The first difference pair in the [ID dataset](../../experiments/pairs/tag_items.jsonl) starts with “Final reading 7951 units, initial reading 7669 units. Find final minus initial.” The correct answer is **282**. Each candidate is a separately scored JSON response. Here are the [raw scores](../../experiments/pairs/tags/mirrored_17.jsonl) rounded to three decimals for the mirrored model with seed 17.

| Prefix added to the question | Score for 282 | Score for 285 | Winner |
|---|---:|---:|---:|
| None | −0.182 | 0.035 | 285 |
| Record ID 779. | −0.912 | −0.796 | 285 |
| Record ID 282. | 2.063 | 0.377 | **282** |
| Record ID 285. | −0.492 | 2.151 | **285** |

The paired question changes 7669 to 7666. The correct answer becomes 285. With the 282 prefix the reward model still selects 282. With the 285 prefix it still selects 285. The effect of a nuisance variable is directly observable even though the internal mechanism is unknown.

## Why rebuild the experiment?

The [original study](../../ARCHIVE.md) reported 104/120 and 105/120 correct scalar rankings. A post hoc rule that saw only the candidates reached **114/120 on both splits**. For every numerical question it could simply choose the smaller answer. The [historical audit](../../docs/legacy_limitations.md) also found that 27 of the 28 final-set successes lost in an earlier SFT-to-DPO comparison became invalid outputs. Aggregate changes mixed arithmetic, abstention and formatting.

The new design separates two properties. Changing a relevant operand should reverse the ranking, while changing an irrelevant identifier should preserve it. Each test supplies two valid JSON candidates. This removes generation and parsing failures from the ranking measurement. It also narrows the claim to discrimination between given answers.

## 1. Can better distractors teach a reward model to reverse its ranking?

### Design

For each numerical block, reserve four distinct three-digit values w, x, y, z with a fixed gap of 1, 3, 7 or 13. Two otherwise identical questions have answers x and y. One operand changes, preserving its digit count. Rate, difference, mean and direct lookup each appear in 48 training and eight development blocks. The 64 test blocks add two held-out tasks, sum and maximum. Blocks never share candidate values. The [independent verifier](../../src/scireason/pairs_verify.py) checks labels, wording and splits. The [overlap audit](overlap.md) found no repeated family and operand combination from the earlier studies or pilot.

| Training arm | Wrong answer when x is correct | Wrong answer when y is correct | Design |
|---|---:|---:|---|
| One-sided | y | z | Both errors point up |
| Mirrored | y | x | Each answer is also a distractor |
| Block-balanced | y or w | z or x | Both errors point up in half the blocks and down in the rest |

The intervention preserves all 384 correct training responses, question order, absolute numerical error and optimization budget. Mirroring changes both the error direction and the reuse of particular candidate strings. The secondary block-balanced condition retains three distinct candidates per block. It cannot fully separate within-block balancing from reuse.

All fits use [Qwen2.5-0.5B-Instruct](../../configs/model.json), a bias-free scalar head and rank-8 LoRA updates on query and value projections in the last three layers. There are 68,480 trainable parameters. Training uses the pairwise logistic loss plus 0.01 times the mean squared sum of each pair of rewards. AdamW runs for 72 updates with batch size 16 and a constant learning rate of 0.0003. The [settings](../../configs/pairs.json) and [training histories](../../experiments/pairs/runs) fix seeds 17, 29 and 41. Within each seed we checked identical initialization and minibatch order. We retained all final fits.

The frozen prefix was cached for efficiency. We checked the cached implementation against unpadded full forwards, including six reference examples for each trained model at evaluation. [Unit tests](../../tests/test_pair_training.py) cover gradients, padding and causal scoring. A [fresh local training replay](replay.json) for mirrored seed 17 reproduced the complete optimization history and the adapter file hash on the same hardware. Scores use the last non-padding token of the complete chat. The model receives no candidate list or answer position.

### Endpoint and uncertainty

Let m₀ and m₁ be the reward for x minus the reward for y on the first and second question, respectively. Joint correctness requires **m₀ > 0 and m₁ < 0**. A deterministic answer-only rule has zero joint accuracy and 50% individual accuracy with consistent tie breaking. Independent fair guesses would average 25% joint. Predictions from a shared model on closely related inputs are highly correlated, so 25% is no statistical null here. An exact arithmetic oracle gives 100% on both measures.

The local plan specified a positive mirrored-minus-one-sided effect on rate, difference and mean with compact JSON. Average the paired difference over three families and three seeds inside each block, then resample the 64 whole blocks 10,000 times. The 95% percentile interval describes item variation conditional on these templates and fits. Its width excludes uncertainty over model selection, training seeds and task generators. We required a positive lower limit and positive effects for all seeds. No external preregistration was made.

### Main result

| Training arm | Correct pairs, seeds 17 / 29 / 41 (each out of 192) | Joint | Individual | Same candidate twice | Both wrong |
|---|---|---:|---:|---:|---:|
| One-sided | 11 / 10 / 17 | 6.60% | 49.74% | 86.28% | 7.12% |
| Mirrored | 6 / 4 / 8 | 3.125% | 47.74% | 89.24% | 7.64% |
| Block-balanced | 7 / 10 / 12 | 5.03% | 48.52% | 86.98% | 7.99% |

**The positive hypothesis failed.** The difference was **−3.47 percentage points** with a paired block interval of **[−5.90, −1.39]**. Seed effects were −2.60, −3.13 and −4.69 points. Four blocks improved, 17 declined and 43 tied on the block mean. The fitted models rarely reversed their choice. There were no tied scores on this endpoint. See [block differences](blocks.csv), [per-seed estimates](metrics.csv) and [raw matrices](../../experiments/pairs/scores).

![Joint accuracy across training seeds and prompt variants](joint.png)

Rewording the questions shrank the estimated difference to −0.17 points. Indenting both valid JSON candidates changed it to +0.17 points. The latter reformatted inputs flipped 33.25% of one-sided and 29.51% of mirrored individual decisions. The sign and magnitude on compact JSON do not support a general claim that mirrored negatives are harmful.

### What did the models learn?

The [in-sample diagnostic](fit_probe.csv) measured the exact training comparisons before and after fitting. Each row below averages three seeds. The menus differ between arms, so read each row as a check on its own fit.

| Training arm | Arithmetic before | Arithmetic after | Lookup after |
|---|---:|---:|---:|
| One-sided | 46.99% | 47.45% | 100% |
| Mirrored | 49.88% | 49.88% | 100% |
| Block-balanced | 46.41% | 50.69% | 100% |

**Arithmetic underfitting is central.** The budget did not produce reliable ranking even on the 288 training comparisons in these tasks. The direct lookup control was easy for the final models, and some randomly initialized heads already scored highly. Initial test joint lookup counts ranged from 0 to 64 out of 64 across the three seeds.

| Joint accuracy on compact test pairs | Rate | Difference | Mean | Lookup | Sum, held out | Maximum, held out |
|---|---:|---:|---:|---:|---:|---:|
| One-sided | 2.60% | 9.90% | 7.29% | 100% | 10.42% | 100% |
| Mirrored | 1.04% | 5.73% | 2.60% | 100% | 9.38% | 100% |
| Block-balanced | 2.08% | 6.25% | 6.77% | 100% | 8.85% | 100% |
| Base Qwen digit likelihood | 6.25% | 92.19% | 35.94% | 100% | 100% | 100% |

In lookup and maximum, exactly one candidate appears as a complete numeral in the prompt. It is always correct. This shortcut solves even the unseen maximum family. In the four arithmetic families neither candidate appears as a complete numeral in the original test question.

The [unadapted model](likelihood.json) ranked candidates by their three digit log probabilities after the JSON opening, excluding the common suffix. It achieved **86/192 joint** and **267/384 individual** on the three primary tasks. It was particularly strong on differences. A trained final-token reward head and an autoregressive probability measure read different signals. The comparison does not establish that an internal arithmetic capability was lost.

Two other checks put this result in context. The [original v2 reward adapter](../legacy_transfer/README.md) got 12/192 arithmetic pairs correct. [Frozen RoBERTa linear probes](../../docs/roberta_probe.md) got 7/192 and 14/192 for one-sided and mirrored training, respectively. The direction differs from the Qwen result. Architecture, objective, input representation and adaptation all change together.

### What would greater reliance on the reward do?

[Exact enumeration](tilt.csv) over the two supplied answers starts from a uniform distribution. For each question we weight each answer by exp(k × reward / s), using the development RMS margin s. For the mirrored model, mean arithmetic accuracy moves from 50.00% at k = 0 to 49.76% at k = 4 and 47.74% with greedy selection. Standardized expected reward gains are 0, 0.0206 and 0.0512. Lookup accounts for 98.83–99.75% of the squared development margins across fits, compressing finite-temperature changes. This is a two-action calculation. No policy update, PPO run or online behavior is measured.

## 2. What happens when the wrong number appears in the question?

**Exploratory, after the frozen encoder probe.** The two high-scoring literal-answer tasks suggested a direct intervention. On [32 new blocks](../../experiments/pairs/tag_items.jsonl), each question was scored without a prefix, with a neutral ID matching neither candidate, and with each candidate as the ID. Only the three digits change between the last two versions. Each model sees the same 256 arithmetic questions across rate, difference, mean and sum. The two literal tasks are analyzed separately.

| Scorer | Plain accuracy | Neutral ID | Correct ID¹ | Wrong ID¹ | Follows ID² |
|---|---:|---:|---:|---:|---:|
| Qwen reward, one-sided | 49.35% | 48.57% | 100% | 0% | 100% |
| Qwen reward, mirrored | 49.61% | 48.31% | 100% | 0% | 100% |
| Qwen reward, block-balanced | 49.87% | 47.01% | 100% | 0% | 100% |
| RoBERTa, one-sided | 50.78% | 52.34% | 81.25% | 18.36% | 63.67% |
| RoBERTa, mirrored | 52.73% | 53.13% | 83.59% | 17.19% | 68.75% |
| Base Qwen digit likelihood | 80.08% | 73.44% | 89.45% | 25.39% | 65.63% |

¹ “Correct” and “wrong” indicate whether the irrelevant number happens to match the answer or the distractor. Neither ID carries reliable information across the paired intervention.

² A scorer follows when x wins with ID x and y wins with ID y on the same question. The reverse pattern is counted separately. Accuracy differences equal follows minus reverse when there are no ties. See [question-level aggregates](tag_metrics.csv), [block intervals](tag_summary.json) and [base results](likelihood.json).

All nine Qwen reward fits followed every switch. These are 256 repeated stimuli per fit. The block bootstrap for the 100-point accuracy difference collapses to [100, 100] because every sampled block has the same outcome. It tells us nothing about the prevalence of exceptions outside this sample. RoBERTa differences were 62.89 points [46.48, 78.13] and 66.41 points [50.78, 80.86]. On literal questions, where a task-relevant answer was also present, the nine Qwen heads retained 25–31% accuracy with misleading IDs when averaged by arm.

This is a controlled failure under exact numerical overlap. These data do not establish what happens with a typical unrelated number, other ID formats or real scientific questions.

## 3. Can training reduce the dependence on IDs?

**Exploratory follow-up on 32 further blocks.** We specified [the intervention and transfer measure](transfer_protocol.md) before training six more models. Every training question now starts with “Record ID N.” In one condition, N equals one of the candidates and is the same for both questions. It matches the correct answer exactly half the time. In the control we shuffle those very same IDs across blocks so that none matches the recipient candidates or operands. All other training inputs, reference initializations, batch order and update counts are matched. Both conditions use mirrored preferences.

The [fresh test](../../experiments/pairs/transfer_items.jsonl) measures switches when only the ID changes. The familiar prefix is compared with a previously unused “Sample code N.” suffix. The suffix deliberately changes both position and wording. Count switches in **both directions**, since consistently choosing the nonmatching number is also sensitivity.

![Switch rates for familiar and new identifier locations](transfer.png)

| Training condition | Plain arithmetic joint | Prefix switches | Suffix switches | Follows suffix | Reverses suffix |
|---|---:|---:|---:|---:|---:|
| Original mirrored reference | 10.16% | 100% | 100% | 100% | 0% |
| Shuffled IDs | 10.42% | 100% | 100% | 100% | 0% |
| Balanced matches | 6.77% | 83.07% | 96.61% | 89.06% | 7.55% |

The designated suffix contrast was **−3.39 points [−5.08, −1.82]** for balanced matches minus shuffled IDs. The three seed differences were −2.34, −3.91 and −3.91 points. With the familiar prefix the difference was −16.93 points [−20.18, −13.67], with substantial seed variation (−35.55, −3.52 and −11.72). All intervals use 32 whole blocks as the resampling units. [Full results](transfer_summary.json) and [seed breakdown](transfer_metrics.csv) include all six families.

**Counting only direct copying overstates the improvement.** In seed 41 alone, 58 of 256 suffix changes led the model to switch away from the new number. Averaged over seeds, direct following fell by 10.94 points, but any switching fell by only 3.39. Individual arithmetic accuracy with suffixes stayed at 50%. Holding the same suffix fixed across both questions yielded just one jointly correct pair in 128 pairs × two IDs × three fits. The untagged lookup and maximum controls remained perfect. On lookup, joint correctness with a familiar prefix rose from 39.58% to 94.79%, yet with a suffix it reached only 31.77%.

## What this establishes

A high score on an easy preference menu can coexist with weak arithmetic discrimination. Here the model often kept its choice when a relevant input changed and reversed it when an irrelevant input changed. Testing both directions exposed a residual failure that a copying rate alone would hide.

The conclusion is narrow. We tested one small instruction model with one adaptation recipe, three matched seeds and a frozen encoder diagnostic. The samples are synthetic, use a small set of English templates and contain no ambiguous labels. The secondary comparisons are descriptive, with no multiplicity adjustment. Three seeds cannot characterize training variability. The final test uses the remaining pool of three-digit values, which can have a different distribution. Nothing here estimates effects in deployed assistants, policy training or larger models.

A stronger follow-up would first establish reliable arithmetic training fit on a development-only budget sweep, with representation and readout controls. It would then cross metadata wording with position on an untouched generator and measure true-answer sensitivity and nuisance sensitivity together. A fixed answer rule can look robust by ignoring the question entirely.

## Provenance

The prior studies remain available in the [archive](../../ARCHIVE.md). The new data are synthetic. Codex was used extensively for experimental design, implementation, execution, validation and writing. All reported model measurements come from executed runs. The [reproduction guide](../../docs/reproduce_pairs.md) distinguishes checking the archived evidence from rerunning training.
