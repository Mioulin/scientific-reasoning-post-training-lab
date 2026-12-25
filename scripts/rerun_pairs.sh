#!/usr/bin/env bash
# Start from the root with the pinned environment active. Never reuse archived Qwen output.
set -eu
device=${1:-cpu}
case "$device" in cpu|cuda|mps) ;; *) echo 'Expected cpu, cuda or mps' >&2; exit 2;; esac
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
cache=$(cd "${2:-.cache/huggingface}" && pwd -P)
out=$(mktemp -d "$PWD/rerun.XXXXXXXX")
echo "Fresh run in $out"
mkdir -p "$out/reports/pairs" "$out/experiments/pairs"
cp -R src configs "$out/"
cp -R reports/roberta_probe reports/roberta_tags "$out/reports/"
cd "$out"
export PYTHONPATH="$PWD/src"
python -m scireason.pairs
python -m scireason.pairs_verify
python -m scireason.tag_items
python -m scireason.transfer_items
python -m scireason.pair_eval train --cache "$cache" --device "$device"
python -m scireason.pair_eval evaluate --cache "$cache" --device "$device"
python -m scireason.pair_stats --write
python -m scireason.fit_probe --run --cache "$cache" --device "$device"
python -m scireason.tag_probe --cache "$cache" --device "$device"
python -m scireason.tag_stats --write
python -m scireason.likelihood --run --cache "$cache" --device "$device"
python -m scireason.transfer_study train --cache "$cache" --device "$device"
python -m scireason.transfer_study evaluate --cache "$cache" --device "$device"
python -m scireason.transfer_stats --write
echo "Review $out/reports/pairs. Frozen encoder references were copied from the archive."
