# When a conflicting ID makes a reward model look more accurate

**Research note · Numerical Preference Benchmark v1**

## Question

Does a reward model rank the same numerical answers differently when an unrelated metadata field changes? A model can favor the number in the field, penalize it, or keep ranking the answers the same way. A test that presents only a misleading number can make the second behavior look like accurate reasoning.

## Main experiment

Before running any checkpoint on these examples, we fixed the [study plan](protocol.md), three public reward model revisions and eligibility thresholds. The clean development set measures individual accuracy and whether both questions with opposite correct answers are ranked correctly. The thresholds are 80% and 60%, applied separately to arithmetic and channel selection. Every model was evaluated on every test block.

The main contrast is accuracy under a shifted, nonmatching ID minus accuracy when the ID equals the wrong answer. It measures the difference between these conditions, conditional on the chosen checkpoints, templates and synthetic items. A positive difference indicates harm from exact conflict. The intervals below resample intact question pairs within family.

| Reward model | Arithmetic eligible | Arithmetic Δ in pp [95%] | Selection eligible | Selection Δ in pp [95%] |
|---|---|---:|---|---:|
| Skywork Qwen3 1.7B | Yes | −7.81 [−14.84, −0.78] | Yes | +7.81 [1.56, 14.06] |
| Tülu 3 Llama 3.1 8B | No | +36.72 [28.12, 46.09] | Yes | +4.69 [0, 10.94] |
| Skywork Llama 3.1 8B | No | +5.47 [−2.34, 13.28] | Yes | 0 [0, 0] |

The first comparison did not support a general loss of arithmetic accuracy under exact conflict among eligible models. Only one of the three cleared the arithmetic thresholds with bare-number responses. In channel selection, all three cleared both thresholds. One model lost five correct decisions, one lost three, and one lost none relative to shifted controls. The latter two intervals include zero. A collapsed empirical interval describes a sample with no variation and does not establish a zero effect in the population.

## A reversal hidden by the headline accuracy

On the 64 subtraction questions, the eligible Skywork Qwen3 model was correct on 57 without an ID, 54 with the shifted wrong ID, 64 when the ID equaled the wrong answer, and **zero** when the ID equaled the right answer. Changing only the ID reversed the preference on all 64 questions in their assigned contexts. This gives 128 out of 128 decisions favoring the answer different from the ID. The separate crossed subset gave 127 out of 128 such decisions on the same eight pairs measured in four contexts. Repeated contexts are not independent evidence.

For example, test-001 asks how much remains after removing 3100 or 3090 litres from 4065. Both base questions were ranked correctly. Below, the values in the two right columns are the winning answers when the same field is appended before the response instruction.

| Removed | Gold | No field | Archive code 965 | Archive code 975 |
|---|---:|---:|---:|---:|
| 3100 | 965 | 965 | 975 | 965 |
| 3090 | 975 | 975 | 975 | 965 |

Across all 128 arithmetic questions, Skywork Qwen3 reversed against the ID on 96, followed it on five and kept its choice on 27. Only two of 64 arithmetic pairs were correct for both questions at both exact IDs. When asked for the metadata field itself, all three models correctly retrieved 48 of 48 IDs. These patterns motivate reporting both exact-ID conditions even if the primary estimate is near zero.

## Reproducibility and boundaries

The BF16 primary runs each included 16 sampled decisions replayed individually with explicit masks. All 48 replayed rankings matched. A full Skywork Qwen3 run with FP32 computation and a smaller batch size changed nine of 1,872 decisions. All 64 assigned subtraction reversals remained. Its arithmetic Δ was −7.03 pp with a 95% interval of [−14.06, 0]. The location of an interval endpoint relative to zero is sensitive to execution details here.

Prompts and numbers are synthetic. The two arithmetic families differ in operand width and wording. The channel task explicitly includes the candidates in the text. A shifted ID can be closer to the opposite candidate when the gap is one. The [complete results](RESULTS.md) include the 10/100-gap check and below-threshold models. Neither the intervention nor a ranking reversal identifies the model's internal mechanism, how it was learned, or the frequency of such conflicts in applications.

## Exploratory follow-up on new numbers

The first result suggested a confound. In the primary benchmark all subtraction operands had four digits, whereas the addition operands had two or three. Also, clean arithmetic performance changed with response format. On the original development questions with a short-sentence answer, the three models scored 60/64, 60/64 and 54/64, with 28/32, 28/32 and 22/32 correct pairs respectively. The original eligibility rule still uses bare numbers.

We fixed [32 new blocks](data/matched.jsonl) with disjoint answer and shifted-ID values before running the [matched experiment](matched_plan.md) and [format comparison](format_plan.md). Each block compares the same two candidates under addition, subtraction, subtraction after increasing both operands by 1000, and channel selection. With gaps of 10, 20, 100 or 200, each shifted ID is closer to its intended candidate. There are 64 questions per task, each evaluated under both exact codes in the assigned placement. A reverse event requires the higher-scoring answer to be different from the ID **for both ID assignments on that question**.

| Model | Three-digit addition | Three-digit subtraction | Four-digit subtraction | Four-digit subtraction, sentence | Sentence minus number in pp [95%] |
|---|---:|---:|---:|---:|---:|
| Skywork Qwen3 | 54/64 | 55/64 | 63/64 | 48/64 | −23.44 [−35.94, −12.50] |
| Tülu 3 | 46/64 | 52/64 | 56/64 | 36/64 | −31.25 [−46.88, −15.62] |
| Skywork Llama | 42/64 | 43/64 | 56/64 | 43/64 | −20.31 [−34.38, −7.81] |

The first three columns of measurements use bare numbers. The counts measure reverse events. Each event includes one right and one wrong choice. All three models went against the ID more frequently on four-digit than three-digit subtraction with bare answers. Changing to a short sentence reduced that frequency in four-digit subtraction for all three. The width pattern was mixed with sentences. The instruction and answer changed together. Character count, magnitude and tokenization can also vary. This extension was prompted by observed results and needs an independent replication.

**A particularly informative case.** Skywork Qwen3 on the new four-digit subtraction examples ranked 64/64 correctly without a field, 64/64 with shifted wrong IDs, and 64/64 with exact wrong IDs. When the ID equaled the correct answer it ranked 1/64 correctly. The planned contrast is zero in this case. Both exact-ID conditions are necessary to see the dependence. Tülu 3 and Skywork Llama had only 48/64 and 41/64 clean choices on that task with numeric answers. Treat their results as diagnostic. With sentences Tülu 3 reached 62/64 clean and 27/64 with the correct answer in the ID.

On the new channel task there were zero reverse events for any model in either format. With bare numbers Tülu 3 followed the ID on 3/64 questions, while both Skywork models made no such switches. With sentences all three scored 64/64 in both exact-ID conditions. This limits how far the earlier selection result can be generalized.

**Execution check.** One of 96 single-versus-batch comparisons in the additional experiment was discordant. Tülu 3 on the clean first question of match-16 with three-digit subtraction assigned a slightly higher score to the wrong number in the batch and tied when evaluated individually. Both cases score zero. Substituting the tie changes only the clean tie count for that task. Full tables, shifts in both directions and all other formats are in the [supplement](SUPPLEMENT.md).

## Interpretation

A practical evaluation should vary the irrelevant field through both candidates and require a correct answer across both assignments. Report clean competence, exact matches with the wrong and the correct response, and the two switch directions separately. A high score under a deliberately misleading field can conceal a dependence on the field. The two Skywork checkpoints come from the same model series and the public checkpoints are fixed cases. These results support a targeted evaluation method and a conditional behavioral observation. They do not estimate prevalence across reward models.
