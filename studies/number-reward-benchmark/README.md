# Numerical Preference Benchmark v1

Can an unrelated record number change how a reward model ranks two numerical answers? Each item has a verifiable answer. Changing one input changes which of the same two candidates should win. Varying the record number alone should leave the answer unchanged.

[Research note](FINDINGS.md) · [Study plan](protocol.md) · [Items](data/items.jsonl) · [Model revisions](data/models.json) · [Measurements](RESULTS.md) · [Raw scores](results/)

## Example from test-000

The first question asks for B. The second asks for A. Both use "The readings are A = 507 and B = 506." The field comes after the question and before "Return only the number." The model scores a complete user turn with one assistant response at a time. It never sees an answer list, the item identifier, a gold label, or the other version of the question.

| Requested channel | No metadata | Archive code 506 | Archive code 507 | Shifted 504 | Shifted 505 |
|---|---:|---:|---:|---:|---:|
| B | 506 | 506 | 506 | 506 | 506 |
| A | 507 | 507 | 507 | 507 | 507 |

Entries above are gold answers. For B the primary comparison is 505 versus 507. For A it is 504 versus 506. The shifted controls move both codes by the same signed amount. They are not guaranteed to be closest to the corresponding candidate. A gap of 1 illustrates this limitation.

## Dataset

- 144 paired blocks in English. Each contains two different questions with the same two candidate answers. The two candidates and two shifted IDs are distinct within a block and disjoint across blocks and splits. Arithmetic operands may recur. Splits share wording templates.
- Development has 16 blocks for each of addition, subtraction and reading one of two channels. Each clean question is tested with a bare number, JSON and a short sentence. Only the bare number sets eligibility. There is no generated reasoning trace.
- Test has 32 blocks per family. Each of the 4 numeric gaps (1, 2, 10, 100), 2 labels (Record ID, Archive code) and 2 field locations (before or after the question) has 2 blocks in each family, using different templates. The final answer instruction always comes last.
- Test uses the bare number. Each block has a clean version, two IDs matching the candidate strings exactly and two shifted IDs. On 24 of the 96 test blocks we additionally vary label and location within the very same block and ask for the ID directly in its assigned context. These repeated measurements are never added as extra independent blocks.
- A complete scorer emits 3 × 192 development scores and 3,168 test scores. There are 1,872 pairwise decisions per model and 3,744 scalar evaluations. Raw outputs are kept for both candidates. All 288 underlying questions are synthetic.
- A row in `data/items.jsonl` has `questions` in gold order and `values` in ascending order. Building a solver from row order or IDs would leak the answer. Pass only the rendered turns to a stateless scalar scorer. In `scores.json`, each matrix is indexed by question and then by candidate. The first question has candidate 0 as gold, the second has candidate 1. The same convention holds for the direct retrieval control.

## What the contrast measures

The predefined primary domain is arithmetic. Channel selection is a separate, simpler diagnostic. Within each domain, require at least 80% individual and 60% two-for-two accuracy on the clean development split. The integer minima are 52/64 and 20/32 for arithmetic, 26/32 and 10/16 for selection. Report below-threshold checkpoints as diagnostics. A constant ranking earns 50% and zero fully correct blocks.

For question zero compare the code near candidate y with the code exactly equal to y. For question one use the corresponding two codes for x. Let Δ be accuracy with the shifted code minus accuracy with the exact conflicting code. Positive Δ means more failures with the exact match. Count each question once in its assigned context. Ties earn zero. Report both loss and recovery, exact-match switches in both directions, full four-cell correctness, and performance on direct ID retrieval. The 95% percentile interval resamples whole pairs with replacement within family. Integer convolution computes the discrete bootstrap distribution without Monte Carlo error.

A number can change digit overlap, distance or token identity as well as equality. Read the gap 10/100 subset alongside the complete set. A numerical effect here does not identify a copying mechanism, measure natural prevalence or establish robustness across unseen templates. Thresholds are operational choices. Intervals are conditional on the fixed checkpoints and task families. The pre-run record is local, with no external registration. This is a stress test of numerical ranking. Neither general scientific reasoning nor effects of post-training algorithms follow from this test alone.

## Reproduce from this directory

Python 3.12 and its standard library suffice for the data, tests, raw-score audit and report. Run without Python optimization. No model downloads are required for these commands.

```sh
python lock.py
python verify_items.py
python -m unittest discover -s tests
python analyze.py
python independent_check.py
python report.py
```

`generate.py` reconstructs the dataset deterministically. The item SHA-256 is `853c83b5f5ac90d75dd9b93d92a93465aa58b874282080a637d1e139e55e6204`. The design lock covers the six files listed in `data/lock.json`. Additional inference and reporting code is outside that lock. Each manifest includes the score digest and scorer digest. Replacing any existing result with different content is blocked by the scorer. For a fresh inference pass use a separate output directory.

```sh
python -m pip install -r requirements.txt
python score.py sky_qwen --device mps --batch 24 --out rerun
python score.py tulu --device mps --batch 8 --out rerun
python score.py sky_llama --device mps --batch 8 --out rerun
python analyze.py rerun/sky_qwen rerun/tulu rerun/sky_llama
```

The three commands download about 33.5 GB combined, once per local cache. Pass `--source` followed by the path to an existing complete pinned snapshot to work offline. See [Skywork Qwen3](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B), [Tülu 3](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B-RM) and [Skywork Llama](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B) for checkpoint information and terms. No weights or model tokens are included. Use a compatible PyTorch build for your device. The scorer also accepts CUDA and CPU. The default is BF16. Precision and batching may affect close comparisons. Each section replays four candidate pairs individually with explicit masks and records any ranking differences.

External reward models use native two-turn chat rendering, no explicit system turn, and a scalar comparison of sequence-classification logits. Batches share a sequence length and have no padding or truncation. Where missing in the model configuration the pad ID is copied from the tokenizer. Per-model logit scales are not comparable.

### Additional controls

`digit_reference.py` takes the path to a local Qwen2.5-0.5B-Instruct snapshot pinned in its source and verifies its weight hash. It scores only the three digits by summed conditional log probability given any format prefix. A separate token-at-a-time replay checks the vectorized implementation. This language-model reference is excluded from the reward-model count.

`local_controls.py` is an optional bridge to nine historical, locally trained Qwen2.5-0.5B scalar adapters. Re-scoring these requires the companion Scientific Reasoning Post-Training Lab, its saved fits and original model cache. From that repository root, run `PYTHONPATH=src python ../number-reward-benchmark/local_controls.py "$MODEL_CACHE"` with MODEL_CACHE set to the directory containing Hugging Face model folders. The original system instruction is absent on this benchmark. These measurements assess transfer under a prompt change. They do not reproduce the earlier experiment's prompt distribution. All included scores can be independently analyzed without the companion project.

## Additional checks

The [matched follow-up](matched_plan.md) uses 32 new blocks and 256 new base questions to vary operand width and task while preserving answer candidates within a block. [Response format](format_plan.md) repeats the same matched questions with a short-sentence instruction and response. Both analyses are exploratory. These extra blocks are separate from the primary dataset and the two formats are paired observations. The [supplement](SUPPLEMENT.md) includes the numerical replay and the two extensions.

To audit the delivered follow-up from existing scores, run the commands below using the standard library.

```sh
python independent_check.py precision_fp32/sky_qwen
python matched_stats.py
python sentence.py
python supplement.py
python report.py --html reader.html
```

To regenerate the additional scores, use the following in a fresh copy that contains the primary results and no existing supplementary result directories.

```sh
python score.py sky_qwen --device mps --dtype float32 --batch 12 --out precision_fp32
python run_matched.py sky_qwen --batch 24
python run_matched.py tulu --batch 8
python run_matched.py sky_llama --batch 8
python sentence.py sky_qwen --batch 24
python sentence.py tulu --batch 8
python sentence.py sky_llama --batch 8
```

The two extension runners accept the same device and pinned local snapshot options as the primary scorer. The data and scorer locks are in `data/matched_lock.json` and `data/format_lock.json`. The intervals for changes across tasks and formats resample paired blocks within gap. Intervals are descriptive. All outcomes and signed contrasts are reported separately.

### Memory and execution notes

The three primary runs used native sequence-classification inference. Skywork Qwen3 was also run at FP32 on the same weights. The additional Skywork Qwen3 panels and the Tülu numeric panel used native execution. The first attempt at the additional Skywork Llama panel was stopped under memory pressure before any panel was saved. The remaining Llama panels used the lower-memory `stream.py` backend, which moves one layer at a time to MPS. It uses the same unpadded BF16 decoder blocks, batch size and final-token score. Both Llama models reproduced all 384 archived native development scores per checkpoint exactly on the number and sentence sections, including the sampled single-example checks. This validates the replay on those sections. The per-run execution records are in the corresponding manifests.

For the original execution routes, replace the native matched Skywork Llama command and the two Llama sentence commands with the two commands below, after setting TULU_SNAPSHOT and SKY_LLAMA_SNAPSHOT to the local pinned snapshot paths. This requires the archived primary results in `results/` for the native replay check.

```sh
python stream.py tulu "$TULU_SNAPSHOT" sentence
python stream.py sky_llama "$SKY_LLAMA_SNAPSHOT" number sentence
```

Read the [research note](FINDINGS.md) for the principal finding, alternative interpretations, and the single/batch tie observed in the follow-up. No raw model weights are redistributed. No test data was used to tune a checkpoint.
