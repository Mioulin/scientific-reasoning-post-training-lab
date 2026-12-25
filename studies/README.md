# Eight experiments on numerical identifiers

Experiments 1 and 2 share a benchmark and scoring pipeline. Each directory below is self-contained. Run commands from the directory of the study you want to reproduce. The same filenames can refer to different modules across studies.

| Study | Research question | Evidence | Reproduction |
|---|---|---|---|
| 1–2 | Can the same ID make a scorer look better or worse? | [Benchmark and results](number-reward-benchmark/FINDINGS.md) · [Plan](number-reward-benchmark/protocol.md) | [Guide](number-reward-benchmark/README.md) |
| 3 | Can pairing a rejected answer with an operand alter later rankings? | [Training study](reward-learning/FINDINGS.md) · [Plan](reward-learning/PROTOCOL.md) | [Guide](reward-learning/README.md) |
| 4 | Can a penalty reduce switching without harming arithmetic? | [Mitigation](reward-mitigation/FINDINGS.md) · [Plan](reward-mitigation/PROTOCOL.md) | [Guide](reward-mitigation/README.md) |
| 5 | Does the pattern transfer to published maths and science questions? | [GSM8K and MMLU](reward-transfer/FINDINGS.md) · [Plan](reward-transfer/PROTOCOL.md) | [Guide](reward-transfer/README.md) |
| 6 | How often does an original number match the answer? | [Source screens](reward-natural/FINDINGS.md) · [Plan](reward-natural/PROTOCOL.md) | [Guide](reward-natural/README.md) |
| 7 | What changes with words, letters and shared calculations? | [Format study](reward-format/FINDINGS.md) · [Plan](reward-format/PROTOCOL.md) | [Guide](reward-format/README.md) |
| 8 | Does the first error in an independent solution matter? | [Worked solutions](reward-stages/FINDINGS.md) · [Plan](reward-stages/PROTOCOL.md) · [Placement follow-up](reward-stages/POSITION.md) | [Guide](reward-stages/README.md) |

The [paper](../paper/When_the_Answer_Matches_the_ID.pdf) groups results by question. The [seven offline reports](https://github.com/Mioulin/scientific-reasoning-post-training-lab/releases/download/paper-v1/Interactive_reports_EN.zip) open locally in a browser after extraction. They include the combined report for experiments 1–2.

## Interpreting the estimates

Experiment 5 reports the raw difference between avoidance and following. Experiment 8 also subtracts the signed change under neutral swaps. Both report switching in either direction after subtracting neutral switching. A small signed effect can coexist with many changes in the winning answer.

Experiments 6 and 7 share contest items. Experiment 8 reuses only the 12 correct matches and their 12 controls for its separate contest check. Its 48 GSM8K questions exclude all 64 GSM8K items scored in Experiment 5. The experiment counts cannot be added to estimate a number of independent observations.

## Replay

From the repository root, use the locked lab environment for the offline unit tests.

```sh
uv sync --locked --extra dev --python 3.12
uv run bash scripts/check_studies.sh
```

For a full reanalysis, work on a copy. Some scripts write tables or recreate data files. The guides distinguish checking archived scores from downloading original sources, extracting model features or fitting new heads. Some full scoring runs require Apple Silicon and substantial local memory. External source files may have changed since extraction.

## Provenance

These are snapshots of seven separate local study repositories. Short commit identifiers in the original plans and guides refer to those original histories. They are not identifiers in the combined GitHub history. The [snapshot manifest](snapshots.json) records the original revision of each study and the English template substitution for the first benchmark. The [paper manifest](../paper/manifest.json) maps manuscript inputs to their source paths and hashes.

The saved protocols document local decisions. They were not externally registered. Source references and model file hashes are included with the relevant study. Consult each upstream provider's terms before obtaining or redistributing its materials.
