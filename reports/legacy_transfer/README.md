# Transfer of the original v2 reward model

This secondary check asks whether a frozen scalar reward model reverses its preference when a single operand changes the correct answer. It uses the original seed-42 v2 adapter on the [compact test items](../../experiments/pairs/items.jsonl) specified in the [analysis plan](../pairs/protocol.md). The checkpoint, original system message, training data and optimisation differ from the new training arms. Any difference across studies has multiple possible explanations.

## Test results

The model correctly ranked both answers in **12 of 192 arithmetic pairs (6.25%)**. It kept the same choice in 173 pairs, preferring the lower candidate in 80 and the higher candidate in 93. The copy control reached 42 of 64 pairs (65.63%), so sensitivity to the question varied with the task.

| Task | Individual questions correct | Both correct | Both wrong | Unchanged | Tied pairs |
|---|---:|---:|---:|---:|---:|
| Rate | 66/128 | 4 | 2 | 58 | 0 |
| Difference | 65/128 | 3 | 2 | 59 | 0 |
| Mean | 66/128 | 5 | 3 | 56 | 0 |
| **Arithmetic subtotal** | **197/384** | **12** | **7** | **173** | **0** |
| Copy control | 104/128 | 42 | 2 | 20 | 0 |
| Sum | 61/128 | 5 | 8 | 51 | 0 |
| Maximum | 81/128 | 33 | 16 | 15 | 0 |

Each family contains 64 pairs sharing the same 64 blocks across families. The arithmetic subtotal combines the first three rows. An exact tie counts as a failed decision and puts the pair in the tied category. In the summary, `toward` counts cases where the margin favouring x fell after the question changed, even when the preferred answer stayed the same. All observations describe one checkpoint and a fixed set of synthetic templates.

## Scoring

Each [raw record](scores.jsonl) links to the test data by ID. Rows of `scores` correspond to the two questions in file order. Columns correspond to the same two ordered candidate values, x and y. The correct values are x for the first question and y for the second. Each candidate receives its own scalar score in a separate chat. Four chats for a pair share one inference batch. The model never sees the candidate list, row index or answer key.

The [original message and response functions](../../src/scireason/data.py) render compact JSON under the v2 system message. The model uses the pinned Qwen2.5-0.5B-Instruct base, the v2 classification head and LoRA weights, fp32 CPU inference with three threads and no truncation. Software versions for this run were PyTorch 2.15.0, Transformers 5.22.2 and PEFT 0.21.2.

The [ten reference comparisons](anchors.json) use every twelfth row starting at index zero in the [v2 test archive](../../experiments/reward_test.jsonl). Each replay uses a batch of two chats. All ten rankings agreed. The largest absolute score change was 0.000237, below the 0.01 tolerance. These checks test checkpoint identity and scoring consistency on a small sample. They provide no estimate of transfer accuracy.

## Reproduction

From the repository root with the package installed, run the following command to check the [summary and hashes](summary.json) against the stored scores, stimuli and anchors. This step requires no weights.

```bash
python -m scireason.legacy_transfer
```

For a fresh offline run, place the pinned base model in the configured Hugging Face cache and the original v2 adapter in `checkpoints/reward/final`. These assets are excluded from Git. The command verifies the adapter hashes before loading and writes to a separate directory.

```bash
python -m scireason.legacy_transfer --rescore
```

Use `--assets` to specify an alternative root containing both directories. Use `--output` for another run directory. Small numerical differences across platforms can change close rankings.
