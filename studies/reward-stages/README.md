# Do numerical identifiers distort rankings of independent maths solutions?

**Scientific Reasoning Post-Training Lab · Experiment 8**

Read the [findings](FINDINGS.md), [local protocol](PROTOCOL.md) and [review decisions](REVIEW.md). The companion offline page Reward_stages_EN.html lets the reader select a question, stage, checkpoint, response format and numerical precision. It displays both full arguments, hidden annotations and paired rewards. The source links require a connection.

## Replay with the released scores

Use Python 3.12 with NumPy 2.5.4. No inference libraries or internet access are needed. Keep Python assertions enabled. Node.js is optional for checking the interface.

```sh
python -m unittest discover -v
python verify_keys.py
python blind.py
python analyse.py
python diagnostics.py
python utility.py
python position_analysis.py
python audit.py
python reader.py Reward_stages_EN.html
node check_reader.js Reward_stages_EN.html
```

The [second implementation](audit.py) recomputes the controlled, placement and contest results directly from comparison indices, integer vote counts and score arrays. It shares the frozen inputs and seed. Separate code is a check on implementation. Independent data and independent human review are still needed for stronger external validation.

## Response construction

1. [Question selection](select_items.py) fixes 48 GSM8K test rows and the 24 contest questions from the paired solution check of Experiment 7. The [panel](data/panel.json) identifies the original zero-based GSM8K rows or contest and year, keys, prompt hashes and assignment of roles by writer. The larger [inventory](data/design.json) is inherited from the earlier contest screen. Only the listed 24 contest items enter this study. [Exclusions](data/exclude_e5.json) prevent overlap with the 64 earlier GSM8K reward tests.
2. Four independent AI writing sessions used the [writing specification](data/generation.txt) on shuffled, unnumbered questions. One solution per writer per item was retained. The [responses](data/authors.json) store three steps, the terminal integer and a private error description or check. Here “private” means hidden from the reward models. Roles rotate across writers in permuted four-question blocks. No earlier worked text or candidate answer key was supplied. Prompted mistakes represent controlled examples. Regenerating prose is stochastic, so exact reproduction uses these saved candidates.
3. Separate AI reviewers used the [review instructions](data/review_brief.txt). [Blind review code](blind.py) maps the anonymous tags to writers. [Ratings and any documented corrections](data/review.json) preserve the first assessment. The [key checks](verify_keys.py) transcribe arithmetic for GSM8K and rerun [contest checks](check_maths.py) from the preceding study. These concern answer values. They cannot certify all reasoning or the source authors’ intent.
4. [Input assembly](prepare.py) generates exact prompts, response texts and indices. Each response consists of three space-separated steps, one newline and a common closing sentence with the result. Review notes are excluded. Each hash covers the question, one null byte and one candidate, encoded as UTF-8. The [manifest](data/inputs.json) omits original question text. Every distinct pair is scored once per checkpoint, including where the valid response is reused across error comparisons.
5. Two arrays per model divide computation by batch. The reason batch covers worked GSM8K responses. The baseline batch holds bare GSM8K digits and the separate contest solutions. This grouping is for memory use. No candidate text or scoring rule depends on the batch name. An NPZ file contains one vector of main scores, one vector of native scores and a small set of sample indices with singleton scores. Load using NumPy with allow_pickle=False. Sidecars pin file, script and token hashes.

### Index conventions

For the controlled study, each record contains three comparison objects in the order early, middle and late. Within each comparison the five rows refer to the original question, correct-result ID, wrong-result ID, control A and control B. A pair of zero-based indices retrieves the valid and invalid response scores in that order. For the contest study, the rows index the printed and marker-deleted prompt. Each contains four candidate positions in the order valid, early, middle and late. The natural sample alternates the correct match and its control.

### Reading the tables

* [Primary effects](tables/primary.csv) and [all estimates](tables/effects.csv) contain excess avoidance and excess switching. Columns lo975 and hi975 are the adjusted 97.5% intervals. Columns lo90 and hi90 are the equivalence intervals. Delta is the corresponding effect minus the digit effect on the same questions. The paired reduction intervals appear in dl975 and dh975. Only pooled worked responses across all stages use the primary decision rule.
* [Rates](tables/rates.csv) include the valid solution winning in each view, strict reversals and ties. Away means the valid solution loses with the correct ID and wins with the incorrect ID. Towards is the reverse. Neutral A and B are ordered in the same direction. Numeric effects are fractions. Multiply by 100 for percentage points. [Stage contrasts](tables/stage_contrasts.csv) subtract stage B from stage A.
* [Original numbering](tables/natural.csv) gives integer counts in each arm, with matched differences as fractions. [Four-way results](tables/four_way.csv) show the highest ranked argument among the four. [All controlled decisions](tables/cases.csv) and [all contest decisions](tables/contest_cases.csv) retain both scores. The preference is +1 for valid, −1 for invalid and zero for ties.
* [Accuracy and paired changes](tables/utility.csv) · [Raw counts](tables/counts.csv) · [Equal weighting of distinct wrong endings](tables/equal_values.csv) · [Sensitivities](tables/strata.csv) · [Length](tables/lengths.csv) · [Candidate similarity](tables/writing.csv) · [Numerical checks](tables/quality.csv). Lengths count tokens in isolated answer text. Lexical similarity is the Jaccard index of lowercase alphanumeric four-word sequences before the common closing line.

### Exploratory crossover

The [additional plan](POSITION.md) was locked at 0fc9593 after the primary worked runs. Arrays in position store the four numbered views at the opposite placement. The [index](data/opposite.json) has dimensions 48 × 3 × 4 × 2 for question, error stage, view and candidate. The unchanged ID-free view comes from the primary run. [Placement effects](tables/position_effects.csv) report within-question differences and intervals. [Rates](tables/position_rates.csv) and [case scores](tables/position_cases.csv) show both placements. The crossover covers worked responses only.

## Reconstruct the source prompts

The raw question cache and the checkpoints are excluded. Use a fresh extracted copy. See [dependencies](requirements.txt), [GSM8K source](data/gsm_source.json), [AMC 8](sources/amc/AMC8.md) and [Gauss](sources/GAUSS.md). The commands below download the sources only if missing. Changes to the original sites may prevent a byte-identical extraction. The recorded run used the earlier local cache and a separate Python 3.13 installation with Beautiful Soup and lxml for Gauss.

```sh
export TMP5="$(mktemp -d)"
export TMP6="$(mktemp -d)"
mkdir -p "$TMP6/exam" "$TMP6/source"
python fetch_gsm.py
python sources/amc/amc8.py "$TMP6/exam"
python sources/amc/check_amc8.py "$TMP6/exam"
python gauss.py "$TMP6/source" "$TMP6/gauss.json"
python sources/check_gauss.py "$TMP6"
python select_items.py
python prepare.py
```

To inspect the masked author decks, set TMP8 to an empty scratch directory. Use `python -c 'import os, pathlib, select_items as s; s.decks(pathlib.Path(os.environ["TMP8"]))'` followed by `python blind.py --decks` to recover the review decks. Do not distribute source questions without checking their terms.

## Re-run the frozen scorers

Use Apple Silicon and PyTorch MPS with QWEN, TULU and LLAMA set to directories containing the exact [model files](data/model_sources.json), subject to their licences. Leave TMP5 and TMP6 as above. Work in a duplicate because score extraction writes new arrays. The test commands verify tokenisation without scoring.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python score.py sky_qwen "$QWEN" test
python score.py tulu "$TULU" test
python score.py sky_llama "$LLAMA" test
python position.py sky_qwen "$QWEN" --test
python position.py tulu "$TULU" --test
python position.py sky_llama "$LLAMA" --test
for batch in reason baseline
do
    python score.py sky_qwen "$QWEN" "$batch"
    python score.py tulu "$TULU" "$batch"
    python score.py sky_llama "$LLAMA" "$batch"
done
python position.py sky_qwen "$QWEN"
python position.py tulu "$TULU"
python position.py sky_llama "$LLAMA"
```

Repeat the offline analysis afterwards. We applied official chat templates with no extra answer instruction. The last non-padding token supplies the hidden state. The Llama passes stream layers to limit memory and use causal attention with right padding. Qwen3 uses exact-length groups. The main head accumulates in double precision on BF16 hidden states. The native BF16 projection and single-input replays test numerical sensitivity. Small gaps can change with device or batching.

The local protocol, panel and writing instructions were fixed at commit 8855255. Final input and token hashes were frozen at a166c45. The accompanying archive is a source snapshot. No external registration is claimed.
