# Reproduce the numerical preference study

Use Python 3.12 from the repository root. The lock file pins PyTorch, Transformers, NumPy and the plotting stack. Every command below is local after dependencies and public base weights are available.

## 1. Audit the archived measurements

```bash
uv sync --locked --extra dev --python 3.12
uv run bash scripts/check_pairs.sh
uv run pytest -q
uv run ruff check src tests
uv run python scripts/plot_pairs.py
```

The audit reads the raw scores without loading model weights. It checks the input generators, label arithmetic, assignment of numbers to blocks, hashes, training order, metric tables and saved reference discrepancies. The tests include fresh calculations from the score matrices. The plots are regenerated from the tables. Hashes detect changes relative to the supplied manifests. They cannot independently attest to an inference run. To do that, rerun the models.

## 2. Train and score Qwen in an isolated directory

```bash
uv run python scripts/download_model.py
uv run bash scripts/rerun_pairs.sh mps
```

The first command downloads the [pinned public base](../configs/model.json) into the local cache. Skip it for an existing cache and pass its absolute directory as the second argument of the shell script. The runner checks the weights and disables Hub network access during inference. Use `cpu` or `cuda` instead of `mps` for other devices. Only Apple Silicon MPS was used for the archived Qwen fits. Expect differences across numerical backends, especially close to ties. The training process is single-device, fp32, without distributed workers.

The runner creates a new `rerun.*` directory on each invocation. It generates the three item sets from source, fits nine original reward models and six follow-up models, computes the fixed-panel tests, and scores candidates with the unadapted language model. All derived Qwen results, logs and adapters go into that directory. Compare `reports/pairs/{summary,tag_summary,transfer_summary,likelihood}.json` and `fit_probe.csv` across directories. Check differences in small margins before comparing aggregate figures. Runtime and binary file hashes can differ. Do not invoke training directly on the archived run logs, which refer to local checkpoints excluded from Git.

The script copies the two frozen encoder reference tables and associated files for the combined ID report. It does not refit the encoder probes or require old v2 weights. To refit the two RoBERTa heads, use a separate copy, follow [the frozen probe instructions](roberta_probe.md) to obtain the local snapshot path, and run the following from that copy with the project environment active.

```bash
python -m scireason.roberta_probe --snapshot "$snapshot"
python -m scireason.roberta_tags --snapshot "$snapshot"
python -m scireason.tag_stats --write
```

For the older v2 checkpoint, see [the historical replay](../reports/legacy_transfer/README.md). That optional remeasurement requires the original adapter. All historical comparisons can be audited from stored scores.

### Rebuild one checkpoint

A clean local replay of the first mirrored fit (seed 17) on the same Mac reproduced every logged update and the SHA-256 of the adapter file. See [the comparison](../reports/pairs/replay.json). This check covers one fit on one backend. The standalone helper below packages the same operations, including the combined training prefix. Compare the saved fields in its new run folder. No timing match is expected.

```bash
uv run python scripts/replay_seed.py --device mps
```

## 3. Trace a result back to its inputs

| Question | Inputs and run logs | Recalculation |
|---|---|---|
| Does negative sampling affect joint correctness? | [Items](../experiments/pairs/items.jsonl), [training](../experiments/pairs/runs), [scores](../experiments/pairs/scores) | `python -m scireason.pair_stats` |
| Did the heads fit training data? | [Initial and final scores](../experiments/pairs/fit_probe) | `python -m scireason.fit_probe` |
| Does digit likelihood give the same answer? | [Language model outputs](../experiments/pairs/likelihood) | `python -m scireason.likelihood` |
| What happens when the record number changes? | [Items](../experiments/pairs/tag_items.jsonl), [Qwen](../experiments/pairs/tags), [RoBERTa](../reports/roberta_tags) | `python -m scireason.tag_stats` |
| Does training with ID collisions transfer? | [Fresh items](../experiments/pairs/transfer_items.jsonl), [runs and scores](../experiments/pairs/transfer) | `python -m scireason.transfer_stats` |

The first axis of a score matrix indexes questions, the second indexes candidates in increasing order. Extra views precede both axes. Compact shared-candidate gold columns are 0 then 1. Both columns are independently scored strings. See [menu construction](../src/scireason/pair_design.py) for the special one-sided control. Scores have arbitrary location and scale. Compare candidates within a question.

## 4. Study chronology

The local Git history records the initial plan (`20b32dd`), pre-run amendment (`7191698`), matched fits before test scoring (`a45ad61`), separate ID protocol (`415e023`), primary results (`d713a4a`), extra baselines (`fec5e1f`) and follow-up protocol (`3f6f66b`). These are local version records. No external preregistration or independent timestamp is claimed. A ZIP export omits Git history. The plans, code, score matrices and results remain in the export.

For portability, the archived console logs from the earlier studies use relative paths in place of the original local project directory. Scores, exceptions and training messages are preserved.
