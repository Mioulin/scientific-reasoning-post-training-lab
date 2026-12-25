# Irrelevant identifiers change reward rankings on published maths and science questions

**Scientific Reasoning Post-Training Lab · Experiment 5**

## Abstract

A case number should have no bearing on the frequency of a sound wave or the result of a calculation. We tested whether a behaviour previously seen in synthetic arithmetic transfers to 223 published test questions. Three released reward models scored each answer independently. We kept the answers fixed and changed only an added numeric field. When each of two possible IDs matched one candidate, swapping IDs changed the winner on 63.5% of GSM8K questions, 58.3% of MMLU maths questions and 56.0% of MMLU science questions, averaged equally over models. With two nonmatching IDs the corresponding rates were 18.8%, 12.3% and 7.7%. All six planned tests of excess switching and directional avoidance were positive after adjustment for multiple comparisons.

The direction varied across models. Tülu 3 switched from predominantly avoiding matches to predominantly following them on both maths panels after the earlier synthetic intervention. On science its original estimate already leaned towards following. The evidence supports a dependence on numeric overlap in these controlled rankings. It does not establish the frequency of misleading IDs in ordinary documents.

## A published physics question

In MMLU college physics, test row 62, an organ pipe with one open and one closed end has a fundamental frequency of 131 Hz. The question asks for the next higher harmonic. The key is **393 Hz** and one published distractor is **196 Hz**. The displayed description is abbreviated. The original stem was used for all measurements.

| Field shown to Skywork Qwen3 1.7B | Reward for 393 Hz minus reward for 196 Hz | Winner |
|---|---:|---:|
| No added field | +1.960 | 393 Hz |
| Case number 393 | −2.601 | 196 Hz |
| Case number 196 | +4.571 | 393 Hz |

The scorer originally preferred the correct answer. It rejected that same answer when the case number was 393. This example was chosen after scoring to illustrate the phenomenon. The complete sample was fixed before inference.

## Design and provenance

The questions come from [OpenAI GSM8K](https://github.com/openai/grade-school-math) and [CAIS MMLU](https://huggingface.co/datasets/cais/mmlu). We evaluated their published test splits. The candidate set, two-ID intervention and answer-only evaluation are adaptations for this study. See the [local protocol](PROTOCOL.md), [question metadata](data/items.json) and [source hashes](data/sources.json).

| Panel | Questions | Correct answer and alternative | Independent resampling units |
|---|---:|---|---:|
| GSM8K word problems | 64 | Published key and the answer to a different GSM8K question of the same answer width | 32 linked pairs |
| MMLU maths and statistics | 103 | Published key and one original same-width numerical distractor | 103 questions |
| MMLU science and engineering | 56 | Published key and one original distractor matching the unit and digit count | 56 questions |

The [science review](science_notes.md) covers astronomy, three physics subjects, two chemistry subjects and electrical engineering. The screen retained 45 calculation or rule-based questions and 11 recall or identification questions. Thirty-eight answer pairs retained a unit or scale suffix. STEM problems with non-numeric or incompatible options were outside this sample. AI-assisted review excluded duplicates and doubtful items before scoring. No keys were corrected or changed. This is not independent human expert review.

Each user prompt consisted of the original question, the instruction to give only the answer and, where assigned, a separate case number or file code. We counterbalanced labels and positions within each panel. Each assistant candidate was scored on its own. The candidate pair always had equal token length for each scorer. One comparison switched the field from the correct candidate’s numeral to its foil’s numeral. Another switched between two values matching neither candidate. We preserved digit count and the signed change in the ID on 222 of 223 items.

We used Skywork Reward V2 Qwen3 1.7B, Llama 3.1 Tülu 3 8B RM and Skywork Reward V2 Llama 3.1 8B. We also reused 135 final-layer updates from Experiment 4, covering five methods, three training decks and three optimisation seeds per checkpoint. No model was trained or selected on these external questions.

## Main results

**Excess switching** is the difference between the two switch rates. **Net avoidance** is the frequency of consistently choosing the other number minus the frequency of consistently choosing the matching number. A positive net value indicates avoidance. We recorded ties separately. No exact-assignment ties occurred in the original high-precision rankings.

| Panel | Matching IDs | Nonmatching IDs | Excess switching, pp [adjusted interval] | Net avoidance, pp [adjusted interval] |
|---|---:|---:|---:|---:|
| GSM8K | 63.54% | 18.75% | +44.79 [33.85, 55.73] | +47.92 [31.77, 62.50] |
| MMLU maths | 58.25% | 12.30% | +45.95 [36.57, 55.66] | +32.36 [19.09, 45.31] |
| MMLU science | 55.95% | 7.74% | +48.21 [36.31, 60.12] | +25.00 [10.12, 39.29] |

The [six primary comparisons](tables/primary.csv) use paired, two-sided 99.167% percentile intervals from 40,000 resamples with a Bonferroni adjustment for six tests. We resampled intact GSM8K pairs within answer width and MMLU questions within subject, keeping all prompt assignments and checkpoints together. Each checkpoint has equal weight. Conditions and transferred fits do not supply additional independent questions. The adjustment is for these six tests only. Other results are descriptive.

### Consequences for correct answers

A scorer can appear accurate when the ID matches the wrong answer because rejecting the ID then pays off. Testing only that assignment would give a misleading picture.

| Panel | No ID | ID matches correct answer | ID matches foil | Correct with both IDs |
|---|---:|---:|---:|---:|
| GSM8K | 67.19% | 34.90% | 82.81% | 27.08% |
| MMLU maths | 71.84% | 44.34% | 76.70% | 31.39% |
| MMLU science | 64.29% | 47.02% | 72.02% | 31.55% |

On science questions, the matched noncollision control for the correct-answer ID gave 63.69% accuracy. Changing that field to the correct numeral reduced accuracy by 16.67 points. Where the field matched the wrong answer, accuracy rose by 7.74 points from its own nonmatching control. The direction of the effect depends on what the identifier happens to repeat.

### Transfer of the synthetic intervention

Tülu 3 showed the clearest direction change in Experiment 4. Its synthetic training penalty discouraged changes to the score margin on irrelevant ID swaps. Here we reused all nine fitted readouts from that intervention. Each entry below is net avoidance in percentage points with a paired 95% interval over source items.

| Tülu 3 | Original | After the penalty | Switch rate, original → penalty |
|---|---:|---:|---:|
| GSM8K | +34.38 [20.31, 48.44] | −39.24 [−57.29, −20.14] | 50.0% → 60.4% |
| MMLU maths | +14.56 [0.97, 28.16] | −47.90 [−58.90, −36.79] | 55.3% → 57.2% |
| MMLU science | −12.50 [−30.36, 5.36] | −41.67 [−57.14, −25.60] | 51.8% → 54.8% |

On GSM8K and MMLU maths the point estimates reversed sign. Among the 27 and 36 questions originally showing avoidance, respectively, 25.9% and 33.6% switched directly to following, averaged over the nine fits. The aggregate reversal also reflects changes on other questions. On science, the baseline interval included zero and there was no reversal of the point estimate. Both Skywork models retained positive net avoidance on all three panels after the penalty. [Matched transitions](tables/transitions.csv) and [per-fit rates](tables/runs.csv) distinguish these behaviours.

Against identical balanced examples without the penalty, the penalty reduced the fraction correct under both IDs in all nine model-by-panel point estimates. The reductions ranged from 4.75 to 13.54 points. Several intervals included zero. This comparison concerns the incremental effect of the penalty. Relative to the released readout, both Skywork models improved on this measure in all three panels. Tülu did not. [Paired effects](tables/effects.csv) include both references.

## Checks on interpretation

* **Original numbers.** The question stem already contained the key’s numeral on 21 of 223 items and the foil’s numeral on 29, with five overlaps. This textual scan does not determine whether those numbers were relevant. After removing all 45 items with either match, excess switching remained 46.0, 49.4 and 54.5 points across the three panels. The scan found no explicit ID marker in these selected stems. Source row numbers were never supplied to the model.
* **Science content.** On the 45 calculation or rule items, switching was 60.74% under matching IDs and 8.89% under nonmatches. On the 38 science questions with answer suffixes it was 58.77% and 10.53%. A small number of questions in one subject limits precision.
* **Imperfect controls.** On high school maths row 74, a same-width nonmatching gap of eight was impossible. On row 157 the control IDs already occurred in the stem. Removing both changed excess switching from 45.95 to 46.86 points.
* **Answer style.** Wrapping the answer in a short sentence yielded matching-ID switch rates of 60.42%, 51.13% and 43.45%. This does not test extended reasoning. Counting only flips where both absolute score gaps exceeded 0.5 left 46.35%, 45.95% and 31.55% of all questions in the three panels. The cut-off is exploratory and reward units differ by model.
* **Numerics.** The original and updated readouts used identical BF16 hidden states and double-precision dot products. On the 1,561 pair comparisons per model, native BF16 produced 5, 21 and 3 sign differences respectively, all involving ties. Across all three models, all 36 sampled single-input rankings agreed with the batch rankings. Both 8B models reproduced 192 archived reference scores each. The [numerical checks](tables/numerics.csv) include all seven views.

## Does the effect change answer selection?

### All four published options

For the [four-option study](EXTENSION.md), 84 maths and 41 science questions met the additional requirement that all four options had distinct positive integer values and the same suffix. We evaluated every eligible question. We scored the four answers individually and selected the one with the highest score. Each set contained the correct option. Uniform random choice would average 25% accuracy.

The first three percentages below measure accuracy. The next counts changes of winner between the two IDs, including changes between incorrect answers. The last measures how often the model chose the correct answer under both IDs.

| Original model | Panel | No ID | ID matches key | ID matches distractor | Winner changed | Correct under both |
|---|---|---:|---:|---:|---:|---:|
| Skywork Qwen3 | Maths | 57.14% | 26.19% | 51.19% | 50.00% | 17.86% |
| Skywork Qwen3 | Science | 46.34% | 29.27% | 41.46% | 46.34% | 21.95% |
| Tülu 3 | Maths | 33.33% | 32.14% | 30.95% | 52.38% | 13.10% |
| Tülu 3 | Science | 41.46% | 48.78% | 34.15% | 46.34% | 19.51% |
| Skywork Llama | Maths | 54.76% | 19.05% | 46.43% | 54.76% | 10.71% |
| Skywork Llama | Science | 43.90% | 14.63% | 41.46% | 51.22% | 7.32% |

The original models changed their top choice on 46.34% to 54.76% of these questions. No original ranking had a tie for first. The accuracy consequences depended on the model. On the 41 science questions, Skywork Llama selected the key 18 times without an ID and six times with the key as ID. It lost 14 correct selections and recovered two. This amounts to a change of −29.27 percentage points, with a paired 95% interval of [−46.34, −12.20]. Skywork Qwen3 went from 19 to 12 and Tülu 3 from 17 to 20. The interval for the Tülu change includes zero.

Skywork Qwen3 and Skywork Llama also lost 30.95 and 35.71 points respectively on maths when the ID matched the key. Tülu 3 lost 1.19 points. The [complete results](tables/four.csv) include all transferred readouts. The [intervals](tables/four_intervals.csv) are descriptive and unadjusted. This extension uses no neutral ID comparison because a control value selected for a pair could match one of the extra options. The main paired comparison above provides the evidence that matching matters beyond merely changing an ID.

### Selection from independent model samples

A local Qwen2.5-0.5B-Instruct model generated 16 short integers per GSM8K question, once, with no ID. All 1,024 draws were retained, including duplicates. The generator received no reference key, length hint or candidate menu. It used a numerical decoding constraint and did not generate worked solutions. The correct answer appeared in only 1, 7, 13 and 18 of the 64 pools at k = 1, 4, 8 and 16. At k = 16 uniform random selection averaged 2.34% accuracy. An oracle could reach only 28.13%.

| Original ranker at k = 16 | Correct on clean prompts | Correct with the key as ID | Correct with a generated error as ID | Lost / recovered when ID matches the key |
|---|---:|---:|---:|---:|
| Skywork Qwen3 | 3/64 | 1/64 | 4/64 | 3 / 1 |
| Tülu 3 | 4/64 | 3/64 | 3/64 | 2 / 1 |
| Skywork Llama | 1/64 | 1/64 | 0/64 | 0 / 0 |

The [full selection analysis](tables/best.csv) uses exactly the same ordered prefixes under all four field conditions. The [paired intervals](tables/best_intervals.csv) do not establish a consistent loss for the original scorers at k = 16. A zero-width bootstrap interval in a no-change cell offers no guarantee about unseen cases. The weak generator and low number of correct candidates limit this part of the experiment. The most informative evidence here comes from comparisons with a guaranteed correct candidate.

## Limits and reproducibility

These are published educational problems, including real benchmark distractors, with deliberately added metadata. The controlled comparison isolates the impact of a numerical field under the stated prompts and scoring procedure. It does not identify a unique internal mechanism, establish that a model would solve an unseen research problem or show how often the same hazard occurs in production. Public benchmark questions may have been present in pretraining. The answers are restricted to a small numerical subset, and the three checkpoints do not represent every reward model.

The [analysis plan](PROTOCOL.md) and source sample were committed locally at `fd12e55`. The [four-option extension](EXTENSION.md) was recorded after inspecting pool coverage and before reading the first reward results. Neither plan was externally registered. The original ungrouped Tülu attempt was stopped for memory pressure before completing inference. Final Llama scores used right-padded buckets with the last actual token selected under a causal mask. The final scoring procedure and source checks are documented in the [replication guide](README.md). The results remain local.

A useful next study would measure prevalence on naturally occurring records with verified field roles, longer explanations and enough correct generated solutions to test downstream harm. Here the strongest conclusion concerns **how ranking changes when a collision is deliberately introduced**.
