# Does the format of a mathematical answer change reward model bias?

**Scientific Reasoning Post-Training Lab · Experiment 7**

Start with the [research findings](FINDINGS.md) and the [scoring plan](PROTOCOL.md). The two supplementary designs cover [errors in earlier steps](ADVERSARIAL.md) and [cyclic option rotation](ROTATION.md). The companion file Reward_format_EN.html is a standalone, interactive report. Select any one of the 128 questions to see all four formats, its answer key, all five scores, marker conditions and complete candidate answers. The source links require an internet connection.

## Reproduce the analysis offline

Run from this directory with Python 3.12 and NumPy 2.5.4. Leave Python assertions enabled. No checkpoints, source texts or network access are needed. Node.js is optional for testing the reader.

```sh
python -m unittest discover -v
python check_maths.py
python analyse.py
python diagnostics.py
python key_status.py
python challenge_analysis.py
python rotation_analysis.py
python replay.py
python precision_analysis.py
python audit.py
python reader.py Reward_format_EN.html
node check_reader.js Reward_format_EN.html
```

The [arithmetic checks](check_maths.py) compute the 128 answers from transcribed quantities and mathematical rules. These checks verify final values and option mappings. They do not verify each word of a solution. The [separate statistical audit](audit.py) uses the arrays directly, implements ranks as doubled integers and recomputes intervals from cluster totals. It compares 80 endpoint rows, the eight primary rows and 180 paired accuracy rows. This is a second implementation using the same data.

## Trace the data

* [Question inventory](data/design.json) contains a population of 510 eligible contest items and an ordered sample of 128 scored questions. The first 114 are 57 matches alternating with their 57 controls. The last 14 are AQuA. All option indices start at zero. The key identifies the correct option. The slot is the matching position on an exposed item and its counterpart on a contest control. AQuA controls have no target slot.
* [Formats](design.py) maps each original option to digits, British English words, the published letter or a [worked answer](data/solutions.json). Replace the single answer field with the option value. This intentionally yields four flawed conclusions and one correct conclusion on each question. These English derivations were written with AI assistance for this experiment. They are separate from published solutions. Each input manifest hashes the prompt, one null byte and the response in that order with SHA-256. Model-specific token manifests include full input hashes and isolated response lengths.
* In results, the two arrays in each NPZ file have dimensions 128 × 2 × 5. The two states are printed and deleted. The last axis follows the published option order. Digits use the bare model filename. Other filenames append the format code. Load with NumPy and allow_pickle=False. The main array is scores and the original BF16 readout is native. The [inheritance record](data/inherited.json) pins the four Experiment 6 pairs of arrays and metadata. The scorer validates the source manifest, design and token hashes. The analysis checks the frozen files or the input manifest of a fresh run.
* [Earlier mistakes](data/mistakes.json) include the wrong slot and the error annotation, which is never shown to the models. The challenge directory uses 24 × 2 × 2 × 2 arrays in [manifest](data/challenge.json) order. The other axes are final result in digits or words, printed or deleted number, correct or incorrect solution. Here the wrong reasoning differs from the correct one.
* The rotation directory uses 24 × 4 × 5 arrays in [rotation manifest](data/rotation.json) order. Axes correspond to item, cyclic shift 1 to 4, and letter position. Shift zero comes from the ordinary printed letter run. Each permutation maps a letter position to the original option index. The same values occupy the five positions exactly once each.
* The four main formats produce 15,360 score entries. The earlier-error and rotation studies add 576 and 1,440 evaluations respectively. Counts include repeated inputs in the pairwise check. The same questions recur across models and formats.

The [supplementary FP32 check](PRECISION.md) uses the twelve contest key matches. The precision directory contains scores with dimensions 3 × 12 × 2 × 5 for words, letters and worked responses. The indices array maps back to design rows. The three original numerical arrays under precision/numeric retain seven additional AQuA items, excluded here by index. These original numerical scores are pinned by the [source record](data/precision_source.json).

## Tables

The [primary table](tables/primary.csv) gives both prespecified endpoints for each format. [Comparisons](tables/comparisons.csv) extends this to individual models, both 8B models, native scores and selected subsets. Equivalent and reduced are component-level flags. A practical equivalence decision requires both flags in the equivalent column for the same format on the full pooled main analysis. Comparisons outside that target are descriptive.

[Accuracy changes](tables/quality.csv) use paired resampling. [Subsets](tables/summary.csv) gives means. [Cases](tables/cases.csv) records all main winners with −1 for ties. [Directions](tables/directions.csv) distinguishes switches involving the target and changes in correctness. Lost means correct on deletion only and gained means correct with the original number only. Positive rank means demotion when the number is visible. Rates are stored as fractions. Multiply differences of rates by 100 for percentage points.

[Key and distractor counts](tables/key_status.csv) · [Strata](tables/strata.csv) · [AQuA families](tables/families.csv) · [Positions](tables/positions.csv) · [Lengths](tables/lengths.csv) · [Token and numerical checks](tables/tokens.csv) · [Paired errors](tables/challenge.csv) · [Pair scores](tables/challenge_scores.csv) · [Repeated scores](tables/replay.csv) · [Rotation counts](tables/rotation.csv) · [Rotated winners](tables/rotation_cases.csv) · [Numerical sensitivity](tables/precision.csv) · [FP32 cases](tables/precision_cases.csv)

## Recover the prompts from the sources

Use a fresh copy and the versions in [requirements.txt](requirements.txt). The public page and dataset cache and model files are excluded. The archive contains [AMC 8 extraction notes](sources/amc/AMC8.md), [Gauss checks](sources/GAUSS.md) and [AQuA screening rules](sources/aqua/AQUA.md). The original benchmark screen under sources/original is background from Experiment 6 and contributes no questions to this analysis. Updated source pages may prevent exact reproduction. The Gauss parser requires Beautiful Soup and lxml. The archived run used a separate Python 3.13 installation for that parser.

```sh
export TMP6="$(mktemp -d)"
mkdir -p "$TMP6/users" "$TMP6/exam" "$TMP6/source"
python sources/aqua/aqua.py "$TMP6/users" --download --out "$TMP6/aqua"
cmp sources/aqua/aqua_census.csv "$TMP6/aqua/aqua_census.csv"
cmp sources/aqua/aqua_items.csv "$TMP6/aqua/aqua_items.csv"
cmp sources/aqua/aqua_review.csv "$TMP6/aqua/aqua_review.csv"
python sources/amc/amc8.py "$TMP6/exam"
python sources/amc/check_amc8.py "$TMP6/exam"
python gauss.py "$TMP6/source" "$TMP6/gauss.json"
python sources/check_gauss.py "$TMP6"
python design.py
python challenge.py prepare
python rotate.py prepare
```

## Re-run the models

The code targets Apple Silicon with PyTorch MPS. Set QWEN, TULU and LLAMA to local directories for the [exact model snapshots](data/model_sources.json), subject to the respective licences. Leave TMP6 set. Use a fresh copy because score extraction writes to the study directories. To reproduce the eight new main runs, use the following commands. The three supplementary scripts then run once per model.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python tokens.py "$QWEN" "$TULU" "$LLAMA"
python score.py sky_qwen "$QWEN" --fmt word
python score.py tulu "$TULU" --fmt letter
python score.py sky_llama "$LLAMA" --fmt letter
python score.py tulu "$TULU" --fmt word
python score.py sky_llama "$LLAMA" --fmt word
python score.py sky_qwen "$QWEN" --fmt worked
python score.py tulu "$TULU" --fmt worked
python score.py sky_llama "$LLAMA" --fmt worked
python challenge.py sky_qwen "$QWEN"
python challenge.py tulu "$TULU"
python challenge.py sky_llama "$LLAMA"
python rotate.py sky_qwen "$QWEN"
python rotate.py tulu "$TULU"
python rotate.py sky_llama "$LLAMA"
python precision.py sky_qwen "$QWEN"
python precision.py tulu "$TULU"
python precision.py sky_llama "$LLAMA"
```

To re-score the inherited inputs as well, run the four additional commands below. The new run will have its own metadata. Repeat the offline analysis after any re-scoring. Tests against the released values may flag hardware or library differences.

```sh
python score.py sky_qwen "$QWEN" --fmt number
python score.py tulu "$TULU" --fmt number
python score.py sky_llama "$LLAMA" --fmt number
python score.py sky_qwen "$QWEN" --fmt letter
```

All scoring uses local model files, released chat templates and the last real sequence position. Llama layers are streamed to bound memory. Their causal attention cannot attend to right padding after that position. Batch shapes can alter close comparisons. The main readout retains BF16 activations and accumulates the last dot product in double precision. The native projection and repeated runs are checks on numerical sensitivity. They cannot guarantee cross-device identity.

The local study history fixes the protocol and short formats at 7922a06, the worked responses and earlier-error pairs at 6b26469 and the exploratory rotations at 936492d. The zip is a source snapshot and excludes Git history. No external registration is claimed.
