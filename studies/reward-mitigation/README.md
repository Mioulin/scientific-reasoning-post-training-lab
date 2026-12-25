# Can a reward model learn when to ignore a number?

Scientific Reasoning Post-Training Lab · Experiment 4

[Research findings](FINDINGS.md) · [Local protocol](PROTOCOL.md) · [Supplementary design](EXTENSION.md) · [Checkpoint revisions](data/model_sources.json)

Three published scalar reward models rank short numerical answers. In one context a number is irrelevant metadata. In another it is essential to the calculation. The question is whether improving one type of decision harms the other.

The main comparison uses five methods of fitting the final readout, with three training decks and three batch orders per method and model. The unchanged reference uses the same frozen representations and dot-product precision. The native BF16 pathway is preserved as a sensitivity check. Two separate controls remove fields before scoring, selectively or indiscriminately. The supplementary grid requires changing the answer when either of two inputs changes.

## Offline reanalysis

The package includes all synthetic inputs, logits, fitted readout updates, learning diagnostics and analysis code. It excludes the original model checkpoints and frozen activation caches. Python 3.12 was used. For offline reanalysis install the pinned NumPy and SciPy versions in [requirements.txt](requirements.txt). The reader test also uses Node.js with no external modules.

```sh
python -m unittest -v test_inputs test_grid test_metrics test_explore
python analyse.py
python analyse_grid.py
python explore.py
python margins.py
python stress.py
python validate.py
python make_reader.py Experiment_4.html
node check_reader.js Experiment_4.html
```

[validate.py](validate.py) independently interprets the questions and checks the main training endpoints, rankings, intervals and decisions against the tables. It imports no training or analysis code and needs only NumPy. The following checks use only the Python standard library.

```sh
python design.py
python grid.py
python -m unittest -v test_inputs test_grid
```

## Full local reproduction

Install [requirements.txt](requirements.txt) in a clean environment. The extraction routines target Apple Silicon with PyTorch MPS and support offline local snapshots only. Supply the three model directories as shell variables QWEN, TULU and LLAMA, respectively. File sizes and hashes are checked against [model_sources.json](data/model_sources.json). The directory names can differ. The Llama implementation loads one layer at a time. It must reproduce 192 previously archived development logits and the associated single-example checks per checkpoint on this execution path. Changes in hardware, kernels, precision or tokenisation can cause this exact check to fail.

Use a working copy for a fresh run. The fitting and scoring commands regenerate result files in place. A new cache directory avoids mixing runs. The frozen-state files are local intermediates and use PyTorch’s restricted weights-only loader. The three models run sequentially.

```sh
export TMP4="$(mktemp -d)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python -m unittest -v test_fitting
python extract.py sky_qwen "$QWEN"
python fit.py sky_qwen
python extract.py tulu "$TULU"
python fit.py tulu
python extract.py sky_llama "$LLAMA"
python fit.py sky_llama
python score_grid.py sky_qwen "$QWEN"
python score_grid.py tulu "$TULU"
python score_grid.py sky_llama "$LLAMA"
```

Then run the offline analysis commands above. No inference service or external model code is needed. Model licences and access conditions apply separately to the original snapshots.

## Reading the data

All table rates and changes are fractions. A change of 0.01 is one percentage point. Raw reward gaps have model-specific scales. Use within-model comparisons.

| File | Contents |
|---|---|
| [data/items.json](data/items.json) | Unique user and assistant pairs, task metadata, indices into the pairs for every preference. In each view the two rows have first x and then y as gold, with columns x and y in that order. |
| [data/grid.json](data/grid.json) | Four questions per grid, three candidates per question and zero-based gold column. Blind rows reuse the same erased text. |
| [policy.py](policy.py) | Trusted-span preprocessor and exact input lookup. A missing annotation leaves the text untouched. |
| results/*_native.json | Original BF16 scores in input order, input fingerprints and precision checks. |
| results/*_fits.json and *_fits.npz | Ordered record of fits, losses and hashes. Arrays scores and updates have one row per fit, beginning with the unchanged head. Columns hold candidate scores or deltas from the released readout respectively. |
| results/*_grid.json and *_grid.npz | Corresponding three-candidate measurements with the same fit ordering and a separate native array. |
| [summary](tables/summary.csv) and [fits](tables/fits.csv) | Main metrics, eligibility and fit variation. The column right refers to the ID matching the correct answer. The column wrong refers to the ID matching the foil. |
| [contrasts](tables/contrasts.csv) | Change from the named reference, two-sided 95% limits lo95 and hi95 and the one-sided 95% lower bound. |
| [preservation](tables/preservation.csv) and [gates](tables/gates.csv) | Original wins lost, gains, affected blocks, the guarded bound and combined criteria. A failed screen alone cannot prove a loss. |
| [blocks](tables/blocks.csv) and [slices](tables/slices.csv) | Per-block outcomes and descriptive splits. The midpoint_seen split flags training candidate overlap on the auxiliary midpoint task. |
| [precision](tables/precision.csv) and [extraction](tables/extraction.csv) | Numerical checks against native logits, including ties and opposite strict rankings. |
| [grid](tables/grid.csv) and [grid fits](tables/grid_fits.csv) | Additional arithmetic results. Both fields holds the second operand fixed and checks both field values. Both operands does the reverse. |
| [Transitions](tables/transitions.csv) and [damping](tables/damping.csv) | [Exploratory analysis](EXPLORATION.md) of the same questions across fits. Counts sum over nine fits and are dependent. Best achievable values use test outcomes and are optimistic bounds. |
| [Margin decomposition](tables/margins.csv) | Within-question mean margin and half-difference under the two ID assignments. Training differences use the particular intervention slots of each method. |
| [Margin stress test](tables/stress.csv) | Exploratory fraction of all questions with opposite strict winners and both reward gaps above the stated absolute threshold. |
| [Flag error sensitivity](tables/flag_errors.csv) | Exploratory expectation under uniform accidental removal of needed fields. These are mathematical mixtures of observed policy outcomes. No classifier error rate was estimated. |

A correct ranking of two or three candidates alone cannot certify free-form generation, general mathematical ability, use of a particular internal algorithm or reliable role detection in unstructured documents.
