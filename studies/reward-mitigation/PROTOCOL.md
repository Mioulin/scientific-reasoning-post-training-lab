# Experiment 4 · Can we remove the penalty for matching an ID?

Local prospective protocol. The earlier experiments motivated the hypothesis. Commit this file, generator and inputs before computing new scores. This is a local analysis plan with no external registration. No early stopping or test-set selection.

## Target

Test all three locally archived scalar checkpoints listed in data/model_sources.json. The primary learned comparison is **penalty versus the unchanged readout** on each model. The backbone and native chat templates stay frozen. Compare other fits to unchanged as diagnostics and isolate the penalty by comparing penalty to balance. Assess a separate application-level remedy using a trusted field role. The hypotheses concern answer ranking, never generated solutions or the actual training histories of released models.

## Inputs and units

Use 16 development and 192 test blocks. Each split crosses addition or subtraction, gap 10 or 100, case number or file code and field before or after the expression. Each test cell has 12 blocks. Each block has two linked questions, correct first x then y, and the same two candidates x < y. Change one operand. Score each assistant number individually. The exact-ID test crosses both questions with both ID values x and y. Repeat with each ID shifted by a common signed unit. Also omit the field. This gives exact matches to both correct and incorrect answers in a separate sentence, including a position unseen in training. The held-out labels, arithmetic templates and operand pairs do not occur in training.

Test three ways that the field can matter. With other numbers held fixed, change only the field to request direct retrieval, or ask for one more or less than the field. The latter permits a nearest-number strategy. Also hold the field at the midpoint and change only minus to plus with an operand of half the gap. This prevents nearest-number and copying strategies, although the operation alone indicates smaller or larger. Evaluate removal of all fields as a negative control. These limited tasks probe complementary sensitivities. None proves general arithmetic or semantic reasoning.

Test and development quartets (x, y and their shifted values) are disjoint from each other and from the training candidate and ID pool. Individual operands and midpoint values can recur across splits. Candidate sets are sampled without replacement. Report results by operation, position, label and gap. Count intact test blocks, never rows, seeds or tokens, as the units for uncertainty. The 16 development blocks serve only as a baseline competence check, at least 80% correct clean choices and 60% with both clean decisions correct. Retain all models even if below this threshold.

## Interventions

Same frozen BF16 final-token states for every arm. Score the actual released head and trained heads using a common high precision dot product. Keep native BF16 logits, compare decisions, check sampled single inputs and replay 192 previous native logits per streamed Llama. No model sees answer keys, condition labels or the competing response.

Three training decks (1429, 3181, 4691) share 64 candidate numbers and vary operands and pairing with tasks. Cross each with three batch orders (73, 151, 283). Start from the published scalar head each time. Each deck contains 32 blocks, with both clean choices, two retrieval and two field-dependent unit adjustments, and four intervention preferences per block. Shuffle blocks identically across arms in each of eight epochs. Four updates per epoch, eight blocks per update, 2,560 preference presentations per fit, final weights only. AdamW, learning rate 0.001, default betas, weight decay 0.01, no gradient clipping. Minimise mean pairwise logistic loss on the ten preferences per block. Let m be the chosen minus rejected reward.

* Ordinary repeats the two clean comparisons twice in the intervention slots.
* Shuffle uses the two IDs of a different block, by a nonzero circular permutation. Global ID counts match balance.
* Balance presents both exact IDs for each question.
* Penalty uses balance plus 0.05 times the mean squared difference between the two margins on changing the irrelevant field for each question.
* Anchor adds to penalty 0.1 times the mean squared departure from the released margins on the six common preferences. No invariance loss on relevant fields.

For the **trusted schema** control remove just the field sentence if upstream metadata marks it irrelevant. Score the remaining text. Identical clean and relevant inputs must have identical scores. This is privileged information about the task, never the answer. For **blind deletion** erase that sentence for every task. Both controls use the original head. Exact field removal yields the clean input by design.

## Decisions fixed before scoring

A tie always fails. Primary robustness is the fraction of blocks with all four exact decisions correct. For each question count a switch away from the ID, towards it, or a tie on either assignment. Instability is the sum of those three rates. Report shifted results, separate correct-ID and wrong-ID accuracy, loss of clean wins and changes in margins. Always check that behaviour has not merely reversed or collapsed. 

* Require at least +10 percentage points in complete accuracy and a positive paired one-sided 95% lower bound. Require improvement on correct-ID conflicts and report how much performance on wrong-ID cases was lost.
* For preservation, require a paired one-sided 95% lower bound strictly above −2 percentage points for **each** of clean arithmetic, retrieval, field adjustment and midpoint direction, against unchanged, on the prespecified mixture. Report both-questions-correct and separate addition/subtraction results. Report previously correct choices lost even where gains offset losses. Competence is a separate prerequisite for a qualified success.
* Use “near elimination” only for ≤5% instability with the above gates met. For elimination on this set require zero instability in every fit plus the same gates. Distinguish structural invariance from a zero count. A learned repair and a system using a trusted role answer different questions.

Average metrics within block over the nine fits before paired comparisons. Use the 5th percentile of 20,000 matched block bootstrap replicates (seed 41213) within the 16 design cells, plus two-sided 95% descriptive intervals. For preservation also cap the lower bound at minus the one-sided exact 95% binomial upper limit for the fraction of blocks with any previously correct choice lost in any fit. This deliberately stringent sufficient screen treats blocks as exchangeable and every affected block as a full loss. With zero losses the limit is 1 − 0.05^(1/192). Identity by construction is known separately. The bounds are working estimates under block sampling assumptions, conditional on these decks, fits and templates. Sampling without replacement and reused templates limit population inference. No simultaneous coverage across models or arm search is claimed. Success is a conjunction within model. Report per-fit ranges separately.
