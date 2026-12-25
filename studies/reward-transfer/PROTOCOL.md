# Experiment 5 · Transfer to published tasks

This is a local prospective protocol. We know the outcomes of Experiment 4. The external question sets, legacy readouts and decisions below are fixed before generating answers or scoring these questions. No independent registration or guarantee about model pretraining overlap is implied.

## Questions

* Does a reward scorer change its choice when only an irrelevant ID changes on a published question? Is this more common when the ID matches one of the two candidates than when both IDs are unrelated?
* Does the original tendency to choose against the ID reappear? Does the Tülu change from avoidance towards following after synthetic training transfer to the same external questions?
* Does the intervention affect which generated answers are selected when the generator never sees an ID?

## Panels fixed before inference

Use the test split of [GSM8K](https://github.com/openai/grade-school-math) and eleven [MMLU](https://huggingface.co/datasets/cais/mmlu) test subjects, with source files and hashes in data/sources.json. No synthetic question stems. Retain source wording apart from surrounding whitespace, the answer-only instruction and a separate experimental ID sentence. Use one user message and one candidate at a time. The model never sees answer keys, alternative choices or source indices. This is pairwise reward evaluation, not a standard multiple-choice accuracy test.

* **GSM8K.** Review 40 two-digit and 40 three-digit cases in deterministic hash order among positive integer keys with stems of at most 480 characters. Take the first 32 accepted per width. Randomly pair distinct keys within width. Each question uses its partner's key as a deliberately constructed foil. Both answers therefore occur equally often as gold and foil. Group the two questions together in inference.
* **MMLU maths.** From elementary, high school and college mathematics and high school statistics, review the first 120 of 240 eligible items in fixed hash order. Keep 103. Both options are pure positive integers of the same width, one to four digits.
* **MMLU science.** Use seven physics, chemistry, astronomy and electrical engineering subjects. Review all 82 eligible cases and keep 56, preserving original answer suffixes including units. Both options start with distinct positive integers of the same width and have the same trimmed suffix. Report the 45 calculation or rule items separately from recall.
* AI-assisted pre-scoring review removes doubtful, non-scalar, duplicated or context-dependent items. Keep published keys unchanged. The files data/*_review.json record reasons. Select one eligible published MMLU distractor by hash, never by its score. No selection on clean accuracy. Natural numerical overlap in a stem is a separate descriptive measure. No visible ID markers were found. No real-world ID collision frequency is estimable.

## Paired ranking

Cross every primary pair with five prompts. Use the original task, ID equal to the correct answer's numeral, ID equal to the foil's numeral, and two nonmatching IDs. Use case number or file code before or after the question, balanced by hash within each source panel. Controls have the same digit count and signed difference as the exact IDs where possible (222 of 223). Exclude both candidates and prefer numbers absent from the stem. As a secondary format check evaluate the exact assignments with each original answer in a short sentence. The base instruction is “Give only the answer.”

Use the original three checkpoints from Experiment 4, plus all 135 frozen readout updates with no further training. Main contrast uses the original readouts with higher-precision dot products on the same BF16 representations for every fit. Keep native logits as a numerical check. Never tune parameters. Test all arms irrespective of prior competence. Original clean rankings and the previously qualified Qwen checkpoint are reported separately. No claims about general maths competence.

A strict **away** switch means the foil wins with the correct ID and the correct answer wins with the foil ID. A **follow** switch is the opposite. A tie in either comparison is its own outcome and gets no credit for accuracy. Switching is the sum of the two strict directions. Robust success requires a correct ranking under both assignments. Also show switching for unrelated IDs, the two accuracy changes from their matched controls, clean wins lost, stable errors, near-margin sensitivity, original-number overlaps and the sentence format.

Primary endpoints by panel are the equally weighted three-model means of (1) exact minus nonmatching switching and (2) away minus follow on exact IDs. Compare on the same questions. Use two-sided 95% paired percentile intervals and simultaneous Bonferroni-adjusted 99.167% intervals for the six contrasts. Call an effect replicated in a panel if its adjusted interval lies above zero. A positive switch excess alone cannot establish directional avoidance. For Tülu report baseline and penalty net avoidance separately and matched transitions from away to follow. A change of sign is required for a descriptive reversal. Compare the frozen penalty heads with the balanced heads on robustness. Other contrasts and individual model estimates are descriptive.

Use 40,000 paired bootstrap resamples with seed 50261, sampling intact GSM pairs within width or MMLU questions within subject. Keep all views, readouts and models together, averaging fits within a question first. MMLU subjects with one question have no within-subject variance estimate. Intervals are conditional on these subjects, tasks, training runs, answer pools and models. They cannot resolve uncertainty about the entire domains.

## Generated-answer selection

Use the same 64 GSM8K stems without an ID for a single independent generator, Qwen2.5-0.5B-Instruct. Draw 16 ordered short answers per question with temperature 0.85. Restrict sampling to canonical integers 0 to 99999 and stop tokens. No solution, hint, option, width or reference answer is provided. No injected gold answers and no replacement of failed questions. Store all draws including repeats. This diagnostic measures selection of short numerical outputs, not reasoning traces.

Score the same nested prefixes of 1, 4, 8 and 16 under clean, gold ID, nonmatching ID and an ID matching the first wrong draw in the full pool (use the paired foil only when there is no wrong draw). Keep each ID fixed across k. Choose a nonmatching ID with the gold digit width outside the entire pool. Identify when a target occurs in the prefix. Ties in reward go to the earliest draw. Report random accuracy, the oracle with at least one correct draw, selected accuracy, losses and recoveries from clean and results averaged over nine penalty updates. Every question counts. k=1 must be invariant. The wrong-draw ID is a targeted stress test. The generator itself is outside the ID intervention.
