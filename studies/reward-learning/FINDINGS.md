# Learning to penalise a repeated number

**Scientific Reasoning Post-Training Lab · Experiment 3**

A reward model can learn to reject an answer that matches an unrelated ID without encountering any ID fields during the controlled training stage. We demonstrated this by changing the pairing between subtraction problems and rejected answers. With fresh scoring heads on frozen Skywork Qwen3 representations, the rate of choosing against both IDs ended at 13.43% in the repeated-operand group and 6.48% in the swapped control. Both rates fell from a high random-initialisation baseline. Clean accuracy remained above 95%. The experiment shows one way this behaviour can arise. It cannot recover a publisher’s training history.

## A matched intervention

Consider two training prompts. Both have the answer 712.

| Question | Preferred | Repeated operand rejected | Swapped control rejected |
|---|---:|---:|---:|
| 1414 − 702 | 712 | 702 | 722 |
| 1434 − 722 | 712 | 722 | 702 |

Each incorrect value has the same frequency and lies ten units from the correct answer. Only the pairing changes. The assignment also changes the numerical relationship between a wrong answer and a number in the prompt. The treatment is therefore a test of repeating an operand, with numerical and textual similarity among the candidate mechanisms.

We used 40 such pairs of prompts per training draw. They occupied 80 of 320 preference presentations. The remaining 240 presentations were identical across conditions. No identifiers appeared in these two curricula. For a given draw and optimisation seed, the initial parameters and presentation order were matched. Each of three draws was crossed with three optimisation seeds. We recorded all 32 updates per fit. The full study included 756 fits at full data volume and 108 fits on half the blocks for the same number of updates.

At test time each question is evaluated with two candidate numbers and two assignments of an irrelevant field. A **reversal** requires a switch against the ID in both directions. If the ID equals x, the model must prefer y. If the ID equals y, it must prefer x. This event contains one correct and one incorrect choice. It is a stronger condition than making one error. Repeating the analysis with both IDs shifted by one unit tests sensitivity to nearby numbers. The 96 test questions come from 48 complete blocks. The 32 development questions are separate.

## Training results

| Learner | Control reversal | Repeated operand reversal | Paired change in pp [95% item interval] | Clean accuracy after treatment | Fits passing both thresholds, control / treatment |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B, fresh head at message end · primary | 83.33% | 100.00% | +16.67 [10.53, 23.50] | 50.58% | 0/9 · 0/9 |
| Qwen2.5, fresh head at last digit | 60.88% | 86.46% | +25.58 [16.55, 33.68] | 47.57% | 0/9 · 0/9 |
| Qwen2.5, LoRA at message end | 83.10% | 100.00% | +16.90 [10.76, 23.84] | 50.46% | 0/9 · 0/9 |
| Qwen2.5, LoRA at last digit | 60.88% | 86.00% | +25.12 [16.20, 33.22] | 48.03% | 0/9 · 0/9 |
| Skywork Qwen3 1.7B, fresh head at message end | 6.48% | 13.43% | +6.94 [3.70, 10.53] | 95.83% | 9/9 · 9/9 |
| Skywork Qwen3, fresh head at last digit | 29.75% | 37.50% | +7.75 [4.75, 11.11] | 95.60% | 9/9 · 9/9 |
| Skywork Qwen3, continued training of the released head | 21.99% | 24.88% | +2.89 [1.16, 4.98] | 95.14% | 9/9 · 9/9 |

**Primary result.** Each of nine paired fits shifted towards rejection. The three draw means were +37.15, +4.86 and +7.99 percentage points. Clean arithmetic remained close to chance. The primary learner also increased reversal on shifted IDs by 50.23 points, and direct ID retrieval fell from 27.89% to zero. This learner illustrates an indiscriminate shortcut. On the small memorisation check its end readout reached 13/16 whereas the final-digit readout reached 16/16. We kept both.

**Transfer to a competent scorer.** With a fresh end head on the frozen Skywork backbone, the nine changes ranged from +5.21 to +9.38 pp. Clean accuracy moved from 96.53% to 95.83% and direct retrieval remained at 100%. Accuracy when the ID matched the correct answer fell by 7.99 pp. Accuracy when it matched the wrong answer rose by 7.87 pp. The change transferred to the label “Batch code”, with reversals rising from 4.63% to 9.72% on that subset. The labels were assigned to different test blocks, so their effects cannot be directly compared as a within-item intervention.

**Exact or merely similar?** On that same Skywork learner, reversals rose by 3.01 pp with shifted IDs. Subtracting the shifted effect from the exact effect gave +3.94 pp [−0.69, +8.45]. Accounting for both following and reversing yielded a change in net avoidance for exact relative to shifted IDs of +10.53 pp [4.63, 16.44]. The two endpoints answer different questions. These data support sensitivity to repeated and nearby numbers. The reversal comparison alone cannot establish a rule unique to exact equality.

**Readout and data volume.** At the last digit, the Skywork control already reversed on 29.75% of test questions, compared with 6.48% at message end. Readout position affects the baseline substantially. LoRA on the final block of the small model produced results close to those of its frozen-feature heads and did not restore clean competence. At half the training volume, the paired change on Skywork's fresh end head was +5.44 pp [2.78, 8.33]. These runs reused half as many blocks more often. They are a sensitivity check on exposure diversity.

## What other training signals do

The following comparisons all use fresh end heads on Skywork Qwen3. Every row passed the clean development thresholds in all nine fits. Percentages are averages across fitted models. “ID right” and “ID wrong” are accuracies conditional on the field matching the correct and incorrect candidate respectively.

| Training slots | Reversal | Following | ID right | ID wrong |
|---|---:|---:|---:|---:|
| Shifted IDs only | 5.8% | 24.3% | 87.5% | 69.0% |
| Rejected answer matches ID, 10% | 31.6% | 11.7% | 64.4% | 84.3% |
| Rejected answer matches ID, 25% | 70.9% | 3.7% | 28.0% | 95.3% |
| Preferred answer matches ID, 25% | 0.0% | 78.6% | 100.0% | 21.4% |
| Both exact IDs, balanced | 9.0% | 18.2% | 83.1% | 74.0% |
| Explicit ID retrieval, 10% | 2.7% | 28.9% | 90.5% | 64.2% |
| Explicit ID retrieval, 25% | 12.4% | 18.2% | 79.6% | 73.8% |

Exposure to an ID paired with the rejected answer produced a much larger shift than the operand intervention. Changing which answer the ID predicted changed the direction of the preference. Explicit retrieval alone produced no monotonic trend at these doses. With extra slots dropped altogether, the common arithmetic examples alone gave 7.6% reversal. Retaining two retrieval slots and dropping the rest gave 9.5%. The removal comparison changes the batch size and amount of training exposure.

## When the groups diverged

After the planned runs finished, we replayed the 540 full-data linear fits and recorded held-out decisions at eight updates. Every loss, final parameter fingerprint and final score panel matched the original fit. This is a retrospective analysis without checkpoint selection. Values below are mean reversal rates for the end-of-message head.

| Backbone and training condition | Initial | Update 1 | Update 4 | Update 16 | Update 32 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 · repeated operand | 31.9% | 100.0% | 100.0% | 100.0% | 100.0% |
| Qwen2.5 · swapped foil | 31.9% | 15.7% | 44.9% | 81.3% | 83.3% |
| Skywork Qwen3 · repeated operand | 50.7% | 39.5% | 33.1% | 17.7% | 13.4% |
| Skywork Qwen3 · swapped foil | 50.7% | 14.9% | 13.0% | 10.0% | 6.5% |
| Skywork Qwen3 · ID equals the rejected answer in 25% of training | 50.7% | 73.4% | 67.7% | 63.7% | 70.9% |

On the small backbone, a single update sufficed for the treatment to reach the ceiling. The swapped arm caught up in part. On the Skywork backbone the two no-ID conditions both attenuated an existing initial preference. Repeated operands preserved more of it. It would be misleading to describe the difference between the final groups as a time trend. High reversal before fitting also shows that a random head can read out a structured feature of an existing backbone. Three random initialisations cannot provide a population estimate of this baseline.

### How often could a random head do this?

As a retrospective check we computed the exact probability for a fresh isotropic Gaussian linear head on each fixed feature panel. For a given question let a and b be the two vectors obtained by subtracting the representation of answer y from the representation of answer x under ID x and ID y respectively. The reversal probability is the angle between a and b in radians divided by 2π. This follows from the angular size of one of the two opposite-sign sectors. The other sector corresponds to following the ID and has equal probability.

The expected reversal rates at message end were 40.73% on Qwen2.5 and 34.26% on Skywork Qwen3. A separate simulation with 4,096 random heads per setting gave 40.33% and 34.14%. Across heads the standard deviations were 33.37 and 33.53 percentage points. The same head scores every question, so its choices can be highly correlated across items. A model can be sensitive to repetition even when no scalar head has yet been fitted. Training influences the direction and strength of the response. The paired comparisons hold the starting vector fixed.

## Why transfer is possible

A scalar head computes the inner product of a weight vector and the model’s representation of a question–answer pair. Let **v** be the average hidden representation of repeated wrong answers minus that of swapped wrong answers in the training intervention. At zero head weights, the difference between the two full-data logistic loss gradients is **v / 8**. This follows because one quarter of examples change rejected answer, their preferred answers cancel and the derivative of the logistic loss is one half at zero margin.

A gradient step therefore pushes the scoring vector in the direction **−v** relative to the control. If this direction also favours answers different from the ID on held-out prompts, rejection can transfer across contexts. The cosine between this direction and the average held-out feature contrast favouring the nonmatching answer was 0.79–0.82 on the Qwen2.5 end representation and 0.73–0.76 on Skywork Qwen3. The test contrast was used only to measure alignment. No held-out answer was used to construct **v**.

This is an exact identity at a zero initial head, verified against the feature matrices. The actual fits used small random weights or the existing head, AdamW and multiple updates. The identity explains a possible direction of learning. The final trained weights also depend on the optimiser and the sequence of batches.

## Removing a component from a released reward head

For each training draw we normalised **v** to a unit direction **u**. We replaced the released weight vector **w** in a local scoring calculation with **w − (w · u)u**. The backbone and all model files remained unchanged. The original and modified scores were computed from the same BF16 hidden states with the final dot product in double precision. The intervention used 80 paired wrong-answer presentations per draw with no identifiers in their prompts.

The original plan specified the Skywork Qwen3 analysis. After seeing its result we fixed an exploratory [extension](TRANSFER.md) to two 8B checkpoints and a stronger control. For each model and draw we removed components of equal magnitude along 128 random directions. We also constructed 128 directions from sign-randomised, centred training contrasts, matching the angle to the scoring vector. The latter controls retain structure from the feature vectors and test whether other data-derived directions have similar effects.

| Released model | Reversal before → after | Change in pp [95% item interval] | Clean accuracy before → after | ID right before → after | ID wrong before → after |
|---|---:|---:|---:|---:|---:|
| Skywork Qwen3 1.7B | 93.8% → 47.6% | −46.18 [−56.94, −36.11] | 92.7% → 94.8% | 6.3% → 48.3% | 97.9% → 88.2% |
| Tülu 3 Llama 3.1 8B | 97.9% → 84.0% | −13.89 [−23.61, −5.56] | 69.8% → 42.7% | 2.1% → 9.4% | 100.0% → 88.2% |
| Skywork Llama 3.1 8B | 96.9% → 59.0% | −37.85 [−47.22, −28.47] | 67.7% → 90.6% | 2.1% → 38.9% | 99.0% → 94.8% |

The table averages the three directions separately for each model. All three preserved perfect direct ID retrieval. On Skywork Qwen3, the fraction of pairs with all four exact-ID decisions correct rose from 1/48 to a mean of 12/48. Reversal on shifted IDs also fell by 40.97 pp. Tülu had zero fully correct pairs both before and after, and its clean accuracy fell substantially. The outcome is diagnostic. Removing this component indiscriminately is unsuitable as a general correction.

**Specificity controls.** For each model, none of 384 ambient random controls reduced reversal as much as the corresponding targeted removal. Among the 384 sign-randomised controls, 40 did so on Skywork Qwen3, one on Tülu and none on Skywork Llama. These counts compare each control with its own draw and are descriptive. The overlap for Qwen3 shows that other data-derived directions also capture relevant variation. The observed component contributes to a broader sensitivity to similarity. Its uniqueness is unresolved.

**Competence and precision.** Using native BF16 inference on the separate development set, Skywork Qwen3 scored 29/32 questions and 13/16 complete pairs, Tülu scored 26/32 and 10/16, and Skywork Llama scored 21/32 and 5/16. The last model fell below both thresholds. Tülu crossed both by the narrowest possible integer margin and reached only 65/96 correct clean test decisions at native precision. This is a different development sample from experiments 1 and 2. Rescoring at common precision changed 1, 3 and 0 of the 768 rankings respectively across development and test. This includes a change from 65 to 67 clean correct test decisions on Tülu. The readout table uses common precision throughout.

## What the study establishes

The counterfactual pairing changes the training signal and the subsequent ranking behaviour under matched conditions. The projected readouts provide a separate intervention on released checkpoints. Taken together, the results support a mechanism in which a representation sensitive to repeated numerical content is available to a scalar head. Preference examples can bias the head towards or away from that content. A penalty can transfer to metadata even when reading a field is a valid operation in other tasks.

The three training draws share a generator and may share numbers. The same test blocks are used for every comparison. Confidence intervals describe variation across blocks at fixed fits, not uncertainty across training populations. Secondary comparisons are exploratory and have no multiplicity correction. The sample covers short synthetic subtraction tasks, two answer candidates and two English templates. These results do not measure effects on real scientific documents, generation quality or the incidence of misleading metadata in deployment. We had no access to the full original training histories of the released models.

For a stronger replication, the next study should freeze the direction before testing on independent task families. It should distinguish literal equality from numerical proximity and digit overlap, and use relevant numbers as a positive control. A successful intervention would preserve arithmetic competence and direct retrieval while improving complete-pair accuracy across both ID assignments.

[Full plan](PROTOCOL.md) · [Extension](TRANSFER.md) · [Code and reproduction guide](README.md) · [Paired estimates](tables/paired_effects.csv) · [Intervention estimates](tables/readout_interventions.csv)
