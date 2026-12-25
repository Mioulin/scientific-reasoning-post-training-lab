# Does reward-model sensitivity to irrelevant IDs transfer to published questions?

Scientific Reasoning Post-Training Lab · Experiment 5

[Research findings](FINDINGS.md) · [Locked design](PROTOCOL.md) · [Four-option extension](EXTENSION.md) · [Science review](science_notes.md) · [Primary estimates](tables/primary.csv)

We used questions from public test splits. The original stems, published keys and independent scoring choices are kept distinct from the experimental ID manipulation. Models compare short candidate answers. This is a test of reward ranking and answer selection. The only new generation stage is an auxiliary GSM8K pool. No training occurred in this experiment.

## Explore the results

Open the companion file `Reward_transfer_EN.html` in a browser. The first example shows the organ pipe question. Use the controls to compare models, switch between matching and nonmatching IDs and see how the same answer pair scored under each readout. The page runs offline. The commands below rebuild it as `Experiment_5.html` from the archived scores.

## Reproduce the analysis offline

Use Python 3.12 with NumPy 2.5.4. The first five steps use only the supplied score archives, metadata and standard library plus NumPy. Node.js is optional for the reader test.

```sh
python -m unittest discover -v
python analyse.py
python four_analysis.py
python audit.py
python verify_four.py
python reader.py Experiment_5.html
node check_reader.js Experiment_5.html
```

The original benchmark files, frozen representations and model weights are excluded. [audit.py](audit.py) independently derives the main rankings, best-of-k selection and six primary intervals. It does not import the study implementations. With the source flag it also verifies the selected texts and official labels. [Test inputs](data/items.json) store source indices, hashes and numeric answers. All indices are zero based. To retrieve actual stems, follow the download instructions below. The score archives contain raw measurements for all models and interventions, including fits where training on synthetic data made the outcome worse.

## Verify inputs against the source datasets

Download only public data files using [fetch.py](fetch.py). PyArrow 26.0.1 reads the Parquet files. The script checks the file hashes in [sources.json](data/sources.json) and does not load remote dataset scripts.

```sh
export TMP5="$(mktemp -d)"
python fetch.py "$TMP5/source"
python design.py
python panels.py
python four.py
python audit.py --source "$TMP5/source"
python verify_four.py --source "$TMP5/source"
```

The GSM8K source is the [OpenAI repository](https://github.com/openai/grade-school-math) and its [published dataset card](https://huggingface.co/datasets/openai/gsm8k). The MMLU source is the [CAIS test split collection](https://huggingface.co/datasets/cais/mmlu) at revision `c30699e8356da336a370243923dbaf21066bb9fe`. Consult the original [GSM8K study](https://arxiv.org/abs/2110.14168) and [MMLU study](https://arxiv.org/abs/2009.03300) for benchmark provenance. Our sample and measurement protocol differ from the original evaluations. No external expertise or authorship is attributed to these dataset creators for the new annotations.

## Reproduce model inference

Use a separate working copy, Python 3.12 and the versions in [requirements.txt](requirements.txt). The local inference code targets Apple Silicon with PyTorch MPS. Use the source data prepared above. Set GEN5 to the directory of the [generator snapshot](data/generator.json). Set QWEN, TULU and LLAMA to local snapshot directories matching [the reward checkpoints](data/model_sources.json). The released models have their own licence and access requirements.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python check_padding.py
python generate.py
cmp "$TMP5/draws.json" data/draws.json
python score.py sky_qwen "$QWEN"
python llama.py tulu "$TULU"
python llama.py sky_llama "$LLAMA"
python four.py sky_qwen "$QWEN"
python four.py tulu "$TULU"
python four.py sky_llama "$LLAMA"
```

The 8B scoring path uses sorted, right-padded inputs in buckets of 16 tokens, groups of at most 32 and bounded GPU work queues. It selects each response’s last real token. The unpadded CPU test in check_padding.py uses a tiny randomly initialised causal model. The archived native references and the sampled single-input comparisons use the actual reward models. Run the offline commands again after scoring. The generator is optional for replay of the main study. Its original frozen file is [draws.json](data/draws.json), with repeated draws retained. A new run writes only to the temporary directory. Library, device or kernel changes can alter generation and close rankings. The layerwise Llama runs must reproduce all 192 native logits from an earlier reference panel before being accepted.

## Trace one decision

1. Find the source row in [items.json](data/items.json). The leading number in the answer and foil determines the two exact IDs. Each source stem goes through [design.py](design.py) and [panels.py](panels.py). A source question has seven views including two short sentence variants.
2. Find its matching id in [indices.json](data/indices.json). Each pair gives the column of the correct response followed by the column of the incorrect response. They are scored independently. A hash represents the rendered user text, a null character and the assistant response. Repeated identical inputs are scored once.
3. Load results/MODEL.npz with NumPy and allow_pickle=False. Row zero of scores uses the released readout. Rows 1 to 45 use the saved Experiment 4 updates on exactly the same states. The native vector records the original BF16 pathway. The data/MODEL_updates.json files contain the row map and hashes from Experiment 4 at commit `1d2ce2e87ffde8e9e773aef6793376bc4841fed7`.
4. For [the four-option study](data/four.json), append the columns of results/MODEL_extra.npz. Index the resulting matrix in original option order. For generated selection the pools in indices.json already contain all 16 positions, including repeated answers.

## Tables

Rates are fractions. A change of 0.01 is one percentage point. A strict switch requires opposite winners. Ties are separate. On an exact match, away means consistently choosing the other number and follow means choosing the ID. Net is away minus follow. Excess is switching under the exact two IDs minus switching under their nonmatching controls.

| Files | Use |
|---|---|
| [primary](tables/primary.csv), [pooled](tables/pooled.csv) | Paired primary intervals and equally weighted original models on each panel and slice. |
| [summary](tables/summary.csv), [runs](tables/runs.csv), [questions](tables/questions.csv) | Overall, per-readout and per-question measurements. Fits are averaged within item before uncertainty estimates. |
| [intervals](tables/intervals.csv), [effects](tables/effects.csv) | Original and transferred rates and fit changes against named controls. |
| [slices](tables/slices.csv), [transitions](tables/transitions.csv) | Numerical overlap, subject, width, role and field location checks. Transition counts for the same item across fits are dependent. |
| [best](tables/best.csv), [best intervals](tables/best_intervals.csv) | Prefix selection with clean, matching, wrong-draw and neutral IDs. Lost and recovered counts use all 64 questions as denominator. |
| [four](tables/four.csv), [four intervals](tables/four_intervals.csv) | Strict rankings with all four original options on the eligible subset. |
| [numerics](tables/numerics.csv) | Native versus high-precision signs, singleton checks and reference replay. Singleton totals cover the entire model and are repeated across domain rows. |
