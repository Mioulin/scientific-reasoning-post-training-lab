# Scientific Reasoning Post-Training Lab

### Which number does a reward model follow?

Change one operand and the correct answer changes. Change a record number and it stays the same. Can a reward model tell the difference?

[Read the study](reports/pairs/research_report.md) · [Check the evidence](docs/reproduce_pairs.md) · [Inspect the data](experiments/pairs) · [See the analysis plan](reports/pairs/protocol.md)

> Final reading 7951 units, initial reading 7669 units. Find final minus initial.

The answer is **282**. The two candidate answers are 282 and 285. With **Record ID 282** in front of this question, a trained reward model prefers 282. With **Record ID 285**, it prefers 285. Both answers are valid JSON, and the scorer evaluates each separately.

This happened on **all 256 arithmetic questions for each of nine reward models** in a controlled ID experiment. It took a second experiment to see how much of that behavior could be changed.

![Switch rates after training with different ID assignments](reports/pairs/transfer.png)

## Three findings

1. **The planned intervention failed.** Mirroring incorrect training answers reduced joint accuracy from 6.60% to 3.125% on 192 held-out arithmetic pairs. The paired difference was −3.47 percentage points, with a 95% block bootstrap interval of [−5.90, −1.39]. The gap nearly vanished after rewording or reformatting. [Primary results](reports/pairs/summary.json)
2. **The reward heads underfit arithmetic.** Final accuracy on their own arithmetic training comparisons was 47–51%. The original language model ranked 86 of 192 test pairs correctly by digit likelihood, using a different scoring rule. [Training checks](reports/pairs/fit_probe.csv) · [Language model baseline](reports/pairs/likelihood.json)
3. **Reduced copying can hide continued sensitivity.** Six additional fits tested IDs that matched the correct candidate half the time. On fresh questions with a new suffix, direct following fell to 89.06%, but another 7.55% of responses switched away from the number. Overall sensitivity remained at 96.61%. [Transfer estimates](reports/pairs/transfer_summary.json)

The primary study compares three training conditions across matched seeds. ID experiments and likelihood controls are exploratory. Evidence covers synthetic two-answer rankings with Qwen2.5-0.5B-Instruct and a [separate frozen RoBERTa probe](docs/roberta_probe.md). No downstream RL or model-scale generalization is claimed.

## Reproduce

```bash
uv sync --locked --extra dev --python 3.12
uv run bash scripts/check_pairs.sh
uv run pytest -q
```

No model download is needed to check the saved results. To rerun training, see the [reproduction guide](docs/reproduce_pairs.md). It covers isolated runs, pinned base weights, output schemas and the limits of the verification. The [related work](docs/related_work.md) explains the design and links to prior research.

## Earlier studies and provenance

The [earlier SFT, DPO, scalar reward and calculator experiments](ARCHIVE.md) remain available. A [new audit](docs/legacy_limitations.md) reconstructs their shortcomings from 30 archived files. A simple candidate-only rule beats the old reward model on both original splits. This motivated the paired test above.

The new experiments use original synthetic inputs. Codex assisted extensively with study design, implementation, running the models, checking results and writing. The repository includes raw scores, batch histories and verification code. Checkpoints and base weights are excluded.
