#!/usr/bin/env bash
# From the repository root, with the project environment activated.
set -eu
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m scireason.pairs_verify
python -m scireason.legacy_audit --check
python -m scireason.legacy_transfer
python -m scireason.pair_stats
python -m scireason.fit_probe
python -m scireason.likelihood
python -m scireason.roberta_probe
python -m scireason.tag_stats
python -m scireason.transfer_stats
