# How reward models learn to reject a repeated number

Experiment 3 in the Scientific Reasoning Post-Training Lab. This repository contains an offline analysis package for a controlled preference-learning study. It uses synthetic English subtraction questions, two alternative numeric answers and one irrelevant metadata field.

[Research note](FINDINGS.md) · [Main plan](PROTOCOL.md) · [8B extension](TRANSFER.md) · [Training and evaluation items](data/items.json)

## How to read the experiment

The training intervention changes whether a rejected answer repeats a subtraction operand. The same two wrong answers can be exchanged between two prompts with the same gold answer. Their frequencies, distances from the target, prompts and correct responses then match exactly. Neither of these two training sets contains an identifier. A held-out intervention substitutes one or the other candidate into a metadata field. Each candidate answer is scored as a separate assistant response.

The primary learner uses a fresh scalar head on the frozen Qwen2.5-0.5B-Instruct backbone. The competence check and every secondary learner are reported, regardless of outcome. The training study uses one general instruction backbone and one backbone that has already undergone reward training. The direct readout study uses three released reward models. Llama models are used in the readout study only. All inferences and fits were local. The study plans were fixed locally and have no external registration.

## Read or reproduce the results without any model downloads

From this directory, use Python 3.12. The first two commands need only the standard library.

```sh
python -m unittest -v test_design
python check_fits.py --complete
python -m pip install numpy==2.5.4
python statistics_e3.py --complete
python intervention_tables.py
python make_reader.py Experiment_3.html
```

The archive includes one JSON file per fit, all raw held-out candidate scores, training and development trajectories, sampled numerical checks, the original and projected head scores, and the aggregate outcomes of the random controls. Model weights, training state caches and personally identifying paths are excluded. The projection controls require local weights to regenerate their internal feature directions. Their per-control outcome measurements are available for offline reanalysis.

| File | Contents |
|---|---|
| [group_means.csv](tables/group_means.csv) | One row per learner, arm and data volume. Rates are fractions. The passed column counts eligible fits out of nine. |
| [paired_effects.csv](tables/paired_effects.csv) | Paired changes within draw and optimiser seed. Each change has a bootstrap interval over test items and separate draw and seed means. |
| [paired_runs.csv](tables/paired_runs.csv) | Same contrasts for each paired fit. |
| [runs.csv](tables/runs.csv) | Individual rates and clean eligibility for each fit. |
| [random_readout.csv](tables/random_readout.csv) | Analytic probabilities and simulations for randomly oriented heads on frozen features. |
| [training_paths.csv](tables/training_paths.csv) | Retrospective measurements at eight updates for all 540 full-data linear fits. |
| [curves.csv](tables/curves.csv) | Number correct on training and development at updates 0, 4, 16 and 32. |
| [references.csv](tables/references.csv) | Frozen released models at native precision, plus the Qwen2.5 instruction-model digit likelihood reference. |
| [readout_interventions.csv](tables/readout_interventions.csv) | Projected versus original readouts at common numerical precision, with both control distributions. |
| [readout_draws.csv](tables/readout_draws.csv) | Feature directions and rates by model and training draw. |
| [feature_alignment.csv](tables/feature_alignment.csv) | Geometric diagnostics on the two training backbones. |
| [projection.csv](tables/projection.csv) | Original Skywork Qwen3 ambient control experiment before the 8B extension. |
| [precision_checks.csv](tables/precision_checks.csv) | Decisions changed between native BF16 and higher precision rescoring of the same final states. |

## Scoring and uncertainty

The raw score tensor axes are 64 blocks, six views, two linked questions, two candidates. Blocks 0–47 are test and 48–63 are development. The views are clean, exact x, exact y, shifted x, shifted y and direct ID retrieval. The first candidate is correct for question zero, the second for question one. A strict tie gets no credit and is counted separately. All three candidate digits are scored jointly by the scalar readout. The instruction model reference sums three conditional log probabilities and is separate from the reward models.

For a fixed question, let the score margin be score(x) − score(y). Reversal requires a negative margin under ID x and a positive margin under ID y. Following requires the opposite. Two equal nonzero signs count as unchanged. A zero margin in either version counts as a tie. Reversal is a paired behaviour, not a fraction of incorrect answers. Congruent accuracy is measured with an ID equal to the gold answer. Conflict accuracy uses the wrong answer. All-four accuracy is the share of blocks correct on both questions under both exact IDs. The continuous avoidance margin equals half of the margin under ID y minus half of the margin under ID x.

The near prefix uses shifted identifiers one unit away from x and y. The net measure subtracts the following rate from the reversal rate. The excess suffix subtracts the shifted version of a metric from its exact version. Delta is shifted conflict accuracy minus exact conflict accuracy. Rates are fractions. Margins are in native score units and are unsuitable for comparisons of scale between learners. Test intervals resample complete blocks within each numeric gap, with identical resamples for paired fits. They are conditional on these templates, draws and checkpoints. Three independent draws and three optimiser seeds form a crossed design. The 864 fits are not independent samples of model training.

## Full inference and training

Use a separate clean working copy containing the source files, plans, requirements and the data directory. Keep the delivered results intact. Fitting refuses to overwrite an existing fit. Set TMP3 to an empty cache directory and supply the following pinned snapshots from the original publishers. No model provider API is called by the scripts. The 8B models are only needed for the extension.

| Environment variable | Snapshot | Revision |
|---|---|---|
| SMODEL | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 7ae557604adf67be50417f59c2c2f167def9a775 |
| LMODEL | [Skywork Reward V2 Qwen3 1.7B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B) | e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc |
| TULU_SNAPSHOT | [Tülu 3 Llama 3.1 8B](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B-RM) | 84e607acab8adab64fa8cdaa26a9391d28362802 |
| LLAMA_SNAPSHOT | [Skywork Reward V2 Llama 3.1 8B](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B) | cba2f842f3f1af2f1b2f0d35e794d789976390c5 |

The reference execution uses Apple Silicon with MPS, Python 3.12.13 and the versions in requirements.txt. The 8B runs stream one layer at a time. Run the commands sequentially.

```sh
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p "$TMP3"
python design.py
python features.py small
python features.py sky
python fitting.py small
python fitting.py sky
python adapters.py
python verify_checkpoints.py
python trajectory.py
python random_baseline.py
python geometry.py
python extended.py tulu "$TULU_SNAPSHOT"
python extended.py sky_llama "$LLAMA_SNAPSHOT"
python interventions.py
python statistics_e3.py --complete
python intervention_tables.py
python check_fits.py --complete
python make_reader.py Experiment_3.html
```

The replay file contains public synthetic development prompts and native scores from the earlier study. The layerwise code requires exact agreement on those 192 scores per checkpoint, including four single-candidate-pair replays. Different hardware or precision may fail this guard. For Qwen2.5 the last-layer adapters reuse cached final-block inputs. Native unpadded forward and gradient checks against the optimised implementation are in results/checks. Activation caches and trainable weights are generated under TMP3. The archive preserves model fingerprints and score archives. Regenerating a fitted checkpoint may depend on device-specific numerical details.

The original plans and implementations are independent of the English dashboard. Model terms remain those of the respective publishers. No claim is made about access to any publisher’s original training examples.
