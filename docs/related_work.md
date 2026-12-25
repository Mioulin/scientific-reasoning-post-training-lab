# When the right answer becomes the distractor

**Can changing the wrong answers used in training teach a scalar reward model to reverse its ranking when one number in a question changes?** The [original benchmark](legacy_limitations.md) makes this question hard to answer. A rule that sees only the candidates gets 114 of 120 rankings right on each split. Every numerical distractor exceeds the correct answer. Choosing the smaller number solves the entire numerical subset.

## What the training comparison isolates

[Gururangan et al.](https://arxiv.org/abs/1803.02324) showed how a classifier could exploit annotation patterns in hypotheses with the premise withheld. In reward modeling, [Mao et al.](https://arxiv.org/abs/2504.06020) separate prompt-free and prompt-dependent rewards and use the former to prioritize training examples. Our answer-only rule diagnoses information available in the dataset. Its success leaves the trained model's strategy unresolved.

[Kaushik et al.](https://arxiv.org/abs/1909.12434) train classifiers on examples and human revisions that change their labels. [OffsetBias](https://arxiv.org/abs/2407.06551) tackles evaluator bias by constructing preference data. [PRISM](https://arxiv.org/abs/2510.19050) changes the learning objective to discourage shortcuts. Our contribution is a controlled comparison of [three ways](../configs/pairs.json) to generate incorrect numerical candidates for the same ranking objective.

In [training block 0](../experiments/pairs/items.jsonl), the final reading stays at 2296. Changing the initial reading from 1649 to 1642 changes the correct difference from 647 to 654. The table illustrates both possible directions for the block-balanced condition.

| Training condition | Distractor when 647 is correct | Distractor when 654 is correct |
|---|---:|---:|
| One-sided | 654 | 661 |
| Mirrored | 654 | 647 |
| Block-balanced, upward | 654 | 661 |
| Block-balanced, downward | 640 | 647 |

All three conditions keep prompts, correct answers, number of comparisons and absolute numerical error fixed. Balancing direction across blocks preserves three distinct candidates per block. Mirroring balances direction within each pair and makes each answer serve once in each role. A difference between these last two conditions could reflect either local symmetry or candidate reuse.

## What a successful reversal means

[Gardner et al.](https://aclanthology.org/2020.findings-emnlp.117/) use small, label-changing edits to probe local decision boundaries. [Winoground](https://arxiv.org/abs/2204.03162) asks models to match two captions to two images. Here each test pair holds both candidate strings fixed across two questions. A pair succeeds only if the model strictly prefers the correct candidate twice. A deterministic answer-only ranking gets at most one question right and zero complete pairs. Independent fair guesses succeed on one quarter of pairs in expectation.

Let `m₀` and `m₁` be the reward for candidate A minus the reward for B under the two questions, with A correct first and B correct second. Define the average margin `b = (m₀ + m₁)/2` and the change `c = (m₀ − m₁)/2`. Both rankings are correct exactly when `c > |b|`. A positive change can fall short of a reversal. Any additive score `R(q,a) = f(q) + g(a)` gives `c = 0`. Passing this check requires an interaction between question and answer. Copying a matching number could suffice on lookup tasks, so arithmetic transfer requires separate evidence.

## Limits of inference

[RM-Bench](https://arxiv.org/abs/2410.16184) varies length and Markdown formatting alongside subtle content changes. Fixing both candidate strings controls their presentation within each contrast. Robustness to reformatting remains a separate question.

[Miller](https://arxiv.org/abs/2411.00640) explains why shared questions call for paired comparisons and related questions need clustering. The six task families share candidate values within each of 64 test blocks. Resampling should keep each block intact across conditions, wordings and seeds. Variation across training runs is a separate uncertainty.

[Eisenstein et al.](https://arxiv.org/abs/2312.09244) found that reward models with similar in-distribution performance could diverge during policy optimization, and ensembles retained shared errors. This experiment measures offline ranking under a controlled change to training data. Claims about downstream policy behavior would require optimizing or selecting policy outputs and independently checking them.
