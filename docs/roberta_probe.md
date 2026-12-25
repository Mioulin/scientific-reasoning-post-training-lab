# A frozen encoder probe for candidate sensitivity

Can a linear score on frozen RoBERTa-base representations use the change in a numerical question to reverse its preference between two fixed answers?

## Results

**The standard panel gives nearly identical point accuracies, yet the two heads switch answers at different rates.** Moving from one-sided to mirrored training produces ten more correct switches and eight more switches in the wrong direction. With shared candidates there were no ties, so each unchanged choice gets one of the two questions right.

| Test view | Training | Correct questions / 768 | Both correct / 384 | Both wrong | Unchanged value | Tied pairs |
|---|---|---:|---:|---:|---:|---:|
| Standard | One-sided | 460 (59.9%) | 86 | 10 | 288 | 0 |
| Standard | Mirrored | 462 (60.2%) | 96 | 18 | 270 | 0 |
| Paraphrase | One-sided | 457 (59.5%) | 86 | 13 | 285 | 0 |
| Paraphrase | Mirrored | 479 (62.4%) | 109 | 14 | 261 | 0 |
| One-sided control | One-sided | 495 (64.5%) | 140 | 29 | 109 | 0 |
| One-sided control | Mirrored | 455 (59.2%) | 132 | 61 | 118 | 0 |

### Which families drive this result?

On standard prompts each family has 128 questions in 64 pairs. Entries below show one-sided training → mirrored training. There were no ties in any family. [Full per-family counts](../reports/roberta_probe/metrics.csv) include the paraphrases and control.

| Family | Point accuracy | Both correct | Unchanged | Both wrong |
|---|---:|---:|---:|---:|
| Rate | 50.8% → 52.3% | 4 → 8 | 57 → 51 | 3 → 5 |
| Difference | 51.6% → 49.2% | 3 → 4 | 60 → 55 | 1 → 5 |
| Mean | 48.4% → 48.4% | 0 → 2 | 62 → 58 | 2 → 4 |
| Lookup | 82.8% → 84.4% | 42 → 44 | 22 → 20 | 0 → 0 |
| Sum | 47.7% → 46.9% | 1 → 0 | 59 → 60 | 4 → 4 |
| Maximum | 78.1% → 79.7% | 36 → 38 | 28 → 26 | 0 → 0 |

**Exploratory check after scoring.** In all 256 standard lookup and maximum questions, the correct candidate appears as a whole number in the prompt and the alternative does not. A rule matching a candidate to a displayed number would therefore solve every one. Even the held-out maximum family admits this shortcut. In the other 512 questions neither candidate appears. The [test for this property](../tests/test_roberta_probe.py) checks exact integer matches.

Lookup and maximum account for 78 of the 86 fully correct pairs with one-sided training and 82 of 96 with mirrored training. On the other four families the heads score 254/512 and 252/512 on individual questions, respectively. Only 8/256 and 14/256 pairs are fully correct. The data support a distinction between displayed and computed answers. They do not identify the features used by the encoder.

## Design

The [plan](../reports/roberta_probe/PLAN.md), [configuration](../reports/roberta_probe/config.json), [code](../src/scireason/roberta_probe.py) and [data](../experiments/pairs/items.jsonl) were identified by [hashes](../reports/roberta_probe/lock.json) before this probe was scored on test. A preliminary run checked the training solve and the structure of dev outputs. No dev or test metric selected the penalty, layers, templates or heads.

Each training item supplies two questions with respective targets x and y, where x < y < z and z is a foil. One head sees larger distractors y and z. The mirrored head sees y and x. Each head fits 384 preferences across four families using the same frozen encoder. Neither sees paraphrases in training. Sum and maximum appear only in the test split.

The tokenizer takes the question and compact JSON answer as two sequences. The representation h is the final hidden state of the first token. For each head, divide the difference between preferred and rejected representations by the root mean squared training difference norm s. For the resulting matrix D with n rows, solve

```text
(DᵀD / n + 0.01 I) w = Dᵀ 1 / n
score(question, candidate) = hᵀw / s
```

There is no intercept. Each candidate is scored in isolation. The test uses the same [x, y] pair for both questions, first with standard prompts, then with paraphrases. The one-sided control changes the second candidate set to [y, z] and uses standard prompts only. A rule that always chooses the smaller value scores 100% on this control and 50% on the shared-candidate test, with zero pairs fully correct on the latter.

## How to read the tables

In [metrics.csv](../reports/roberta_probe/metrics.csv), point accuracy counts correct questions out of twice the pair count. A tie earns no point credit. Both-correct, both-wrong, mixed and tied pairs partition each row. Unchanged counts pairs where the model selected the same numerical answer twice. On shared candidates, that equals the mixed count. In the one-sided control only y can be selected twice, so `same_rank` separately tracks a preference for the lower or higher alternative on both questions. The [raw scores](../reports/roberta_probe/scores.jsonl) list candidates in ascending order for each question. Higher scores win.

## Scope and reproducibility

This is a diagnostic of linear readout from a frozen masked-language encoder. It differs from a LoRA reward experiment in architecture, objective, input serialization and trainable parameters. It cannot attribute a difference between experiments to architecture alone. Candidate values repeat across the six families within a block. Each wording uses the same 64 test blocks. Treat pooled results as descriptive. A correct pair may reflect copying, local token features or a numerical rule.

Run from the repository root. The first command uses only the Python standard library and checks the hashes, input pairings, shared scores and all counts against the archived scores. It does not rerun the encoder.

```bash
PYTHONPATH=src python -m scireason.roberta_probe
```

To regenerate the scores in a separate checkout, use the pinned project environment and a matching local snapshot. The command below uses the usual Hugging Face cache path and replaces the three generated files in that checkout. All loading is offline. A different CPU or numerical library may change scores near ties. The [manifest](../reports/roberta_probe/manifest.json) records runtime versions, fitting diagnostics and file hashes. The original masked-language output head is intentionally unused.

```bash
snapshot="$HOME/.cache/huggingface/hub/models--roberta-base/snapshots/e2da8e2f811d1448a5b465c236feacd80ffbac7b"
PYTHONPATH=src python -m scireason.roberta_probe --snapshot "$snapshot"
```
