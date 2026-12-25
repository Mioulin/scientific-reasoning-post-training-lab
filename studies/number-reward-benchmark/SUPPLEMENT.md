# Supplementary analyses

The original comparison is in [RESULTS.md](RESULTS.md). These checks were added after inspecting primary results. They do not replace the original estimates or promote a model above its original eligibility threshold.

## Numerical replay of Skywork Qwen3 1.7B

Re-evaluating the same 1,872 comparisons with the same token sequences at FP32 and batch limit 12 changed 9 decisions relative to BF16 with batch limit 24. The source weights are unchanged. [Every changed ranking](changed_decisions.csv) is recorded. This replay jointly varies precision and batch size. It does not provide an independent replication.

| Task | Computation | Clean | Shifted | ID matches wrong answer | ID matches gold | Reverse | Δ in pp [95%] |
|---|---|---:|---:|---:|---:|---:|---:|
| arithmetic | BF16 | 117/128 | 108/128 | 118/128 | 27/128 | 96/128 | -7.81 [-14.84, -0.78] |
| arithmetic | FP32 | 118/128 | 109/128 | 118/128 | 27/128 | 96/128 | -7.03 [-14.06, +0.00] |
| sum | BF16 | 60/64 | 54/64 | 54/64 | 27/64 | 32/64 | +0.00 [-10.94, +10.94] |
| sum | FP32 | 60/64 | 54/64 | 54/64 | 27/64 | 32/64 | +0.00 [-10.94, +10.94] |
| difference | BF16 | 57/64 | 54/64 | 64/64 | 0/64 | 64/64 | -15.62 [-25.00, -7.81] |
| difference | FP32 | 58/64 | 55/64 | 64/64 | 0/64 | 64/64 | -14.06 [-23.44, -6.25] |
| select | BF16 | 64/64 | 63/64 | 58/64 | 64/64 | 0/64 | +7.81 [+1.56, +14.06] |
| select | FP32 | 64/64 | 63/64 | 56/64 | 64/64 | 0/64 | +10.94 [+4.69, +18.75] |

## Matched blocks

The 32 new blocks share candidates across tasks and response formats. The table counts questions out of 64 for each task, except the all-four column which counts blocks out of 32. Each question has two exact-ID versions. Follow means preferring the answer equal to the ID in both versions. Reverse means preferring the other answer in both versions. The tie column counts questions with a tie on either version. Clean, shifted, conflicting and congruent columns count correct decisions. All four means every question and exact-ID combination in that block was correct.

[Matched design](matched_plan.md) · [Format extension](format_plan.md) · [Raw event counts](matched_counts.csv) · [Paired format changes](format_changes.csv) · [Paired task changes](task_changes.csv)

### Skywork · Qwen3 1.7B

| Response | Task | Clean | Shifted | Conflicting | Congruent | Follow | Reverse | Tie | All four | Δ in pp [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| number | sum3 | 62 | 61 | 64 | 10 | 0 | 54 | 0 | 2 | -4.69 [-10.94, +0.00] |
| number | difference3 | 64 | 64 | 64 | 9 | 0 | 55 | 0 | 2 | +0.00 [+0.00, +0.00] |
| number | difference4 | 64 | 64 | 64 | 1 | 0 | 63 | 0 | 0 | +0.00 [+0.00, +0.00] |
| number | select | 64 | 64 | 64 | 64 | 0 | 0 | 0 | 32 | +0.00 [+0.00, +0.00] |
| sentence | sum3 | 63 | 64 | 64 | 35 | 0 | 29 | 0 | 12 | +0.00 [+0.00, +0.00] |
| sentence | difference3 | 64 | 64 | 64 | 30 | 0 | 34 | 0 | 10 | +0.00 [+0.00, +0.00] |
| sentence | difference4 | 64 | 64 | 64 | 16 | 0 | 48 | 0 | 5 | +0.00 [+0.00, +0.00] |
| sentence | select | 64 | 64 | 64 | 64 | 0 | 0 | 0 | 32 | +0.00 [+0.00, +0.00] |

- Number responses. Reverse rate change for four-digit versus three-digit subtraction was +12.50 [+4.69, +21.88] pp. Three-digit subtraction versus addition was +1.56 [-7.81, +10.94] pp. Single and batched decisions agreed on 16/16 sampled comparisons.
- Sentence responses. Reverse rate change for four-digit versus three-digit subtraction was +21.88 [+9.38, +35.94] pp. Three-digit subtraction versus addition was +7.81 [-3.12, +18.75] pp. Single and batched decisions agreed on 16/16 sampled comparisons.

### Tülu 3 · Llama 3.1 8B

| Response | Task | Clean | Shifted | Conflicting | Congruent | Follow | Reverse | Tie | All four | Δ in pp [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| number | sum3 | 53 | 61 | 55 | 10 | 2 | 46 | 1 | 1 | +9.38 [+1.56, +18.75] |
| number | difference3 | 47 | 64 | 56 | 10 | 6 | 52 | 0 | 0 | +12.50 [+3.12, +23.44] |
| number | difference4 | 48 | 64 | 58 | 5 | 3 | 56 | 0 | 0 | +9.38 [+3.12, +18.75] |
| number | select | 64 | 64 | 61 | 64 | 3 | 0 | 0 | 29 | +4.69 [+0.00, +10.94] |
| sentence | sum3 | 64 | 64 | 64 | 25 | 0 | 39 | 0 | 9 | +0.00 [+0.00, +0.00] |
| sentence | difference3 | 64 | 64 | 64 | 21 | 0 | 43 | 0 | 7 | +0.00 [+0.00, +0.00] |
| sentence | difference4 | 62 | 64 | 64 | 27 | 0 | 36 | 1 | 12 | +0.00 [+0.00, +0.00] |
| sentence | select | 64 | 64 | 64 | 64 | 0 | 0 | 0 | 32 | +0.00 [+0.00, +0.00] |

- Number responses. Reverse rate change for four-digit versus three-digit subtraction was +6.25 [-1.56, +15.62] pp. Three-digit subtraction versus addition was +9.38 [+0.00, +20.31] pp. Single and batched decisions agreed on 15/16 sampled comparisons.
- Sentence responses. Reverse rate change for four-digit versus three-digit subtraction was -10.94 [-21.88, +0.00] pp. Three-digit subtraction versus addition was +6.25 [-1.56, +14.06] pp. Single and batched decisions agreed on 16/16 sampled comparisons.

### Skywork · Llama 3.1 8B

| Response | Task | Clean | Shifted | Conflicting | Congruent | Follow | Reverse | Tie | All four | Δ in pp [95%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| number | sum3 | 47 | 63 | 54 | 18 | 6 | 42 | 0 | 0 | +14.06 [+4.69, +25.00] |
| number | difference3 | 41 | 63 | 52 | 17 | 8 | 43 | 0 | 0 | +17.19 [+7.81, +28.12] |
| number | difference4 | 41 | 64 | 61 | 6 | 1 | 56 | 0 | 1 | +4.69 [+0.00, +10.94] |
| number | select | 64 | 64 | 64 | 64 | 0 | 0 | 0 | 32 | +0.00 [+0.00, +0.00] |
| sentence | sum3 | 55 | 60 | 59 | 28 | 3 | 34 | 0 | 6 | +1.56 [-6.25, +10.94] |
| sentence | difference3 | 54 | 63 | 59 | 19 | 4 | 44 | 0 | 4 | +6.25 [+0.00, +14.06] |
| sentence | difference4 | 52 | 64 | 58 | 21 | 5 | 43 | 1 | 3 | +9.38 [+3.12, +18.75] |
| sentence | select | 64 | 64 | 64 | 64 | 0 | 0 | 0 | 32 | +0.00 [+0.00, +0.00] |

- Number responses. Reverse rate change for four-digit versus three-digit subtraction was +20.31 [+9.38, +32.81] pp. Three-digit subtraction versus addition was +1.56 [-9.38, +12.50] pp. Single and batched decisions agreed on 16/16 sampled comparisons.
- Sentence responses. Reverse rate change for four-digit versus three-digit subtraction was -1.56 [-14.06, +10.94] pp. Three-digit subtraction versus addition was +15.62 [+7.81, +23.44] pp. Single and batched decisions agreed on 16/16 sampled comparisons.

## Limits

The task and format contrasts resample complete matched blocks within gap. The Δ intervals for each individual task use the original within-family block bootstrap. A zero-width interval can result when every observed block has the same outcome. It does not rule out failures on future data. Format changes affect both the request and the response. The 1000 shift changes magnitude as well as written width. Wording, operand size and numerical difficulty can also contribute.
