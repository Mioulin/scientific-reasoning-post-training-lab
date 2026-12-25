# What the archived scores measure

This post hoc audit uses saved outputs from two separate studies on Qwen2.5-0.5B-Instruct. No training or inference was repeated. The raw results stand. The controls below narrow their interpretation.

## The v2 reward benchmark admits a shortcut

A rule that never sees the question gets **114/120 on each split**. It chooses null when available, otherwise prefers `unsupported` in label pairs or the smaller number in numerical pairs. Every numerical distractor in the original pairs exceeds the target. Just six of the 36 claims in each split are supported. The rule was chosen after inspecting the data. Its success reveals information in the candidates themselves and leaves the model's actual strategy unresolved.

| Correct rankings | Test | Final |
|---|---:|---:|
| Original scalar reward | 104/120 | 105/120 |
| Both JSON answers indented | 87/120 | 92/120 |
| Same sentence appended to both | 77/120 | 81/120 |
| Sentence appended only to the wrong answer | 22/120 | 7/120 |
| Numerical subset, original larger distractor | 50/60 | 51/60 |
| Same questions, smaller distractor | 37/60 | 44/60 |

The [scoring code](../src/scireason/reward_evaluation.py) stores each candidate's score separately. Re-pairing them keeps the prompt fixed. Indenting both answers preserves valid JSON but reverses 20 correct test rankings and recovers three errors. Appending prose breaks the JSON contract. When only the wrong answer gets the sentence, 98 test rankings are wrong, including 16 that were already wrong. The paired loss is **82 of 104** initially correct rankings. These perturbations do not isolate verbosity.

## The direct SFT–DPO comparison depends on abstention and formatting

In the separate tool study, each split has 144 questions. The 432 responses per trained method repeat those questions across seeds 42, 43 and 44. The primary score requires a valid schema and a correct answer.

| Direct prediction | Test correct | Final correct | Final invalid | Final numerical correct | Required abstentions met on final |
|---|---:|---:|---:|---:|---:|
| SFT | 66/432 | 70/432 | 75/432 | 12/288 | 22/72 |
| DPO | 71/432 | 52/432 | 191/432 | 11/288 | 4/72 |

Always returning a valid abstention scores 24/144 (16.67%) on either split. It fails every answerable question. On final, SFT misses 50 required abstentions with valid but wrong outputs. DPO misses 29 with valid outputs and 39 with invalid ones, and abstains once on an answerable question.

Pairing each final response by question and seed shows **27 of 28** SFT successes lost under DPO became invalid outputs. DPO gained ten correct responses elsewhere. In `missing_rate` alone, SFT gets 22/36 and DPO 0/36, with 34 invalid DPO outputs. Omitting that family changes the comparison to 48/396 versus 52/396. This sensitivity check retains the full split as the primary result. The overall difference offers little evidence about a change in numerical ability.

## Where tool transfer failed

Of 2,016 calculator-mode predictions across both splits and all seven policies, 235 failed JSON parsing and 1,753 had the wrong container or keys. The remaining 28 executed only numeric literals. Five came from questions requiring abstention. None yielded a correct response. The calculator prompt changed the required output from a number to an expression string. These data show a failure to produce usable programs under that prompt. They cannot establish the effect of execution on well-formed programs.

## Reproduce from a checkout

Run from the repository root with Python 3.12. Only the standard library is needed.

```bash
PYTHONPATH=src python -m scireason.legacy_audit --check
PYTHONPATH=src python -m scireason.legacy_audit
```

The first command verifies the tracked outputs without writing them. The second rebuilds them. [Input hashes](../reports/legacy_audit/inputs.sha256) identify all 30 files. [Reward comparisons](../reports/legacy_audit/reward.csv) count losses and gains relative to original rankings on the same questions. [Tool results](../reports/legacy_audit/toolstudy.csv) include per-seed and pooled rows. Select one level of aggregation to avoid double counting. [Paired transitions](../reports/legacy_audit/sft_to_dpo.csv) distinguish valid wrong answers from invalid outputs.
