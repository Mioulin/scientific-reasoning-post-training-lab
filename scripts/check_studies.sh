#!/usr/bin/env bash
# Run the study suites separately to keep their module names isolated.
set -eu
cd "$(dirname "$0")/../studies"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for study in number-reward-benchmark reward-learning reward-mitigation reward-transfer reward-natural reward-format reward-stages
do
  printf '\nRunning %s\n' "$study"
  (
    cd "$study"
    if [ "$study" = number-reward-benchmark ]; then
      python -m unittest discover -s tests
    else
      python -m unittest discover
    fi
  )
done
