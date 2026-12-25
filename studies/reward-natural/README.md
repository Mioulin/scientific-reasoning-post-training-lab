# Do existing question numbers affect reward rankings?

**Scientific Reasoning Post-Training Lab · Experiment 6**

Read the [paper-style report](FINDINGS.md), [local scoring protocol](PROTOCOL.md) and [additional numerical check](PRECISION.md). The companion offline explorer is Reward_natural_EN.html. It opens on AMC 8 2005 Q5 and lets the reader inspect each of the five raw scores for every model and view. The commands below rebuild the page.

## Reproduce the paper tables from saved scores

Use Python 3.12 and NumPy 2.5.4. These steps require no network, model weights, original question texts or API keys. The last command optionally uses Node.js to test the interface. Keep Python assertions enabled throughout.

```sh
python -m unittest discover -v
python analyse.py
python scorecheck.py > independent_counts.csv
python check_intervals.py
python robustness.py
python reader.py Reward_natural_EN.html
node check_reader.js Reward_natural_EN.html
```

[scorecheck.py](scorecheck.py) re-derives raw counts and ranks directly from the archives. [check_intervals.py](check_intervals.py) recomputes both paired tests by resampling pre-aggregated counts and doubled rank changes. They use independent implementations of the statistics on the same data. They do not constitute replication by another laboratory.

## Trace a result

* [design.json](data/design.json) contains all 510 eligible contest records, the 128 rows for scoring and the SHA-256 fingerprints of every prompt and answer. The number and letter arrays hash the user text, one null byte and the assistant text in that order. The ordered 128 include every verified match, even when the unnumbered winner was already wrong. The 57 contest controls were assigned without replacement. AQuA has seven additional controls with no paired target slot.
* In results/MODEL.npz, scores and native have shape 128 × 2 × 5, with original first, label removed second, then options in published order. Index by position in the rows array, starting from zero. Load with NumPy and allow_pickle=False. The slot is the matching answer position or the same position on a paired control. The key is the published correct position. A tied winner is recorded as −1. A positive rank change means the target was ranked lower when printed. Lost means correct only after deletion, recovered means correct only on the original.
* The three numerical models share the same questions. sky_qwen_letter uses an option letter as the assistant response and is excluded from the numerical pool. The precision directory uses a separate indices array to map the 19 additional FP32 rows back to the 128-question inventory. JSON sidecars pin hashes, runtimes and numerical checks.
* [Primary results](tables/primary.csv) · [All comparisons](tables/contrasts.csv) · [Model and source estimates](tables/summary.csv) · [Joint frequencies](tables/joint.csv) · [AQuA families](tables/families.csv) · [Individual winners](tables/cases.csv) · [Matching](tables/matching.csv) · [Exploratory comparisons](tables/supplement.csv) · [Precision](tables/precision.csv) · [Margins](tables/margins.csv) · [Single-input pairs](tables/singletons.csv) · [Run checks](tables/checks.csv).
* Rates are fractions. Rank changes are in positions. In the joint table, model_events counts decisions and any_model_items counts distinct questions. The column conditional divides by eligible matching decisions. The joint column divides by the full eligible frame times the model count, for events requiring a detected collision. It cannot measure arbitrary changes on unscored nonmatches.

## Audit the original data

Read the source-specific notes on [original benchmarks](sources/original/README.md), [AQuA](sources/aqua/AQUA.md), [AMC 8](sources/amc/AMC8.md) and [Waterloo](sources/GAUSS.md). The archive excludes original question texts, webpage caches and checkpoint weights. Public source addresses and content hashes are supplied. Upstream changes can prevent a byte-identical replay. All source-specific rules were chosen before reward inference. An HTML list marker is part of the rendered document, even though extractors that discard list structure would omit it.

Use the dependencies in [requirements.txt](requirements.txt) for the following steps. The recorded environment used Python 3.12 for inference and analysis and a separate Python 3.13 environment with Beautiful Soup and lxml for the Gauss extraction. To avoid changing this release, work in a fresh extracted copy.

```sh
export TMP6="$(mktemp -d)"
mkdir -p "$TMP6/users" "$TMP6/exam" "$TMP6/source"
python sources/original/fetch_original.py "$TMP6/original"
python sources/original/census.py --source "$TMP6/original" --out "$TMP6/screen"
cmp sources/original/counts.csv "$TMP6/screen/counts.csv"
cmp sources/original/rows.csv "$TMP6/screen/rows.csv"
python sources/aqua/aqua.py "$TMP6/users" --download --out "$TMP6/aqua"
cmp sources/aqua/aqua_census.csv "$TMP6/aqua/aqua_census.csv"
cmp sources/aqua/aqua_items.csv "$TMP6/aqua/aqua_items.csv"
cmp sources/aqua/aqua_review.csv "$TMP6/aqua/aqua_review.csv"
python sources/amc/amc8.py "$TMP6/exam"
python sources/amc/check_amc8.py "$TMP6/exam"
python gauss.py "$TMP6/source" "$TMP6/gauss.json"
python sources/check_gauss.py "$TMP6"
python design.py
```

## Recompute the scores

This path targets PyTorch MPS on Apple Silicon. Use local snapshot directories QWEN, TULU and LLAMA matching the [model manifest](data/model_sources.json), subject to the models’ access and licence conditions. Leave TMP6 set to the source audit cache above. The scorer verifies local checkpoint files. It applies the original chat templates and scores the last non-padding token. The two Llama checkpoints are read layer by layer in the main run. Their causal attention cannot see right padding after the last real token. The FP32 replay uses equal-length groups. Close rankings can change across devices and libraries.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python score.py sky_qwen "$QWEN"
python score.py sky_qwen "$QWEN" --fmt letter
python score.py tulu "$TULU"
python score.py sky_llama "$LLAMA"
python precision.py sky_qwen "$QWEN"
python precision.py tulu "$TULU"
python precision.py sky_llama "$LLAMA"
```

Run the analysis commands again after recomputing scores. Snapshot-specific regression tests flag changes to the archived examples. The code for the original scoring plan was frozen at local commit 66282ec. The subsequent AMC script edits change formatting and equivalent Python syntax. All extracted records were rechecked against their frozen hashes. No model work was sent to an external inference service.
