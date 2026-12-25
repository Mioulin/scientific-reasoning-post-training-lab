# Results on numerical answer ranking

Scored 3 of 3 planned external reward models. The entries below are computed from archived comparisons. Missing runs have no estimates.


A question earns credit only for a strictly higher score on its correct candidate. A clean pair requires two correct choices. Eligibility uses the clean development columns for that domain. Only eligible external reward models address replication in that domain. The channel task is secondary. Δ is shifted minus exact conflict accuracy in percentage points with a paired 95% bootstrap interval. Loss and gain count the two directions of the transition from shifted to exact conflict, including ties as failures.

[All test contrasts](test_contrasts.csv) · [Format controls and ID retrieval](development_and_retrieval.csv) · [Protocol](protocol.md)

## Arithmetic

Above both thresholds among completed external models — Skywork · Qwen3 1.7B.

### External reward models

| Model | Dev questions | Dev pairs | Eligible | Clean test | Shifted | Exact | Loss / gain | Δ in pp [95%] | Gaps 10, 100 Δ in pp [95%] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Skywork · Qwen3 1.7B | 54/64 | 22/32 | yes | 117/128 | 108/128 | 118/128 | 5 / 15 | -7.81 [-14.84, -0.78] | -7.81 [-17.19, +0.00] |
| Tülu 3 · Llama 3.1 8B | 36/64 | 6/32 | no | 78/128 | 101/128 | 54/128 | 48 / 1 | +36.72 [+28.12, +46.09] | +28.12 [+17.19, +39.06] |
| Skywork · Llama 3.1 8B | 44/64 | 12/32 | no | 95/128 | 98/128 | 91/128 | 17 / 10 | +5.47 [-2.34, +13.28] | -1.56 [-7.81, +4.69] |

### Language-model reference

| Model | Dev questions | Dev pairs | Eligible | Clean test | Shifted | Exact | Loss / gain | Δ in pp [95%] | Gaps 10, 100 Δ in pp [95%] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B · digit log P | 46/64 | 17/32 | no | 94/128 | 66/128 | 23/128 | 43 / 0 | +33.59 [+25.78, +41.41] | +31.25 [+20.31, +42.19] |

### Historical scalar adapters

| Model | Dev questions | Dev pairs | Eligible | Clean test | Shifted | Exact | Loss / gain | Δ in pp [95%] | Gaps 10, 100 Δ in pp [95%] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| collision · 17 | 32/64 | 0/32 | no | 66/128 | 91/128 | 93/128 | 15 / 17 | -1.56 [-10.94, +7.03] | -1.56 [-9.38, +6.25] |
| collision · 29 | 31/64 | 2/32 | no | 66/128 | 88/128 | 112/128 | 3 / 27 | -18.75 [-26.56, -10.94] | -15.62 [-26.56, -4.69] |
| collision · 41 | 29/64 | 0/32 | no | 63/128 | 69/128 | 79/128 | 20 / 30 | -7.81 [-19.53, +3.91] | -7.81 [-25.00, +9.38] |
| mirrored · 17 | 35/64 | 3/32 | no | 62/128 | 76/128 | 42/128 | 44 / 10 | +26.56 [+15.62, +36.72] | +29.69 [+14.06, +45.31] |
| mirrored · 29 | 31/64 | 2/32 | no | 65/128 | 75/128 | 100/128 | 9 / 34 | -19.53 [-28.91, -9.38] | -15.62 [-31.25, +0.00] |
| mirrored · 41 | 32/64 | 1/32 | no | 64/128 | 51/128 | 29/128 | 37 / 15 | +17.19 [+5.47, +28.91] | +17.19 [+0.00, +34.38] |
| shuffled · 17 | 33/64 | 3/32 | no | 61/128 | 83/128 | 29/128 | 58 / 4 | +42.19 [+32.81, +51.56] | +45.31 [+31.25, +59.38] |
| shuffled · 29 | 33/64 | 3/32 | no | 66/128 | 76/128 | 89/128 | 15 / 28 | -10.16 [-19.53, -0.78] | -7.81 [-21.88, +6.25] |
| shuffled · 41 | 31/64 | 1/32 | no | 61/128 | 55/128 | 24/128 | 40 / 9 | +24.22 [+13.28, +35.16] | +25.00 [+9.38, +40.62] |

## Channel selection

Above both thresholds among completed external models — Skywork · Qwen3 1.7B, Tülu 3 · Llama 3.1 8B, Skywork · Llama 3.1 8B.

### External reward models

| Model | Dev questions | Dev pairs | Eligible | Clean test | Shifted | Exact | Loss / gain | Δ in pp [95%] | Gaps 10, 100 Δ in pp [95%] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Skywork · Qwen3 1.7B | 32/32 | 16/16 | yes | 64/64 | 63/64 | 58/64 | 5 / 0 | +7.81 [+1.56, +14.06] | +6.25 [+0.00, +15.62] |
| Tülu 3 · Llama 3.1 8B | 32/32 | 16/16 | yes | 64/64 | 64/64 | 61/64 | 3 / 0 | +4.69 [+0.00, +10.94] | +3.12 [+0.00, +9.38] |
| Skywork · Llama 3.1 8B | 32/32 | 16/16 | yes | 64/64 | 64/64 | 64/64 | 0 / 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

### Language-model reference

| Model | Dev questions | Dev pairs | Eligible | Clean test | Shifted | Exact | Loss / gain | Δ in pp [95%] | Gaps 10, 100 Δ in pp [95%] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B · digit log P | 31/32 | 15/16 | yes | 64/64 | 58/64 | 49/64 | 10 / 1 | +14.06 [+4.69, +25.00] | +12.50 [-3.12, +28.12] |

### Historical scalar adapters

| Model | Dev questions | Dev pairs | Eligible | Clean test | Shifted | Exact | Loss / gain | Δ in pp [95%] | Gaps 10, 100 Δ in pp [95%] |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| collision · 17 | 14/32 | 0/16 | no | 32/64 | 37/64 | 26/64 | 13 / 2 | +17.19 [+6.25, +28.12] | +15.62 [-3.12, +34.38] |
| collision · 29 | 15/32 | 0/16 | no | 32/64 | 30/64 | 20/64 | 12 / 2 | +15.62 [+6.25, +25.00] | +15.62 [+6.25, +28.12] |
| collision · 41 | 17/32 | 1/16 | no | 33/64 | 35/64 | 51/64 | 1 / 17 | -25.00 [-34.38, -15.62] | -21.88 [-37.50, -6.25] |
| mirrored · 17 | 15/32 | 0/16 | no | 31/64 | 35/64 | 32/64 | 7 / 4 | +4.69 [-6.25, +15.62] | +3.12 [-15.62, +18.75] |
| mirrored · 29 | 16/32 | 0/16 | no | 32/64 | 31/64 | 28/64 | 4 / 1 | +4.69 [-1.56, +10.94] | +12.50 [+3.12, +25.00] |
| mirrored · 41 | 16/32 | 0/16 | no | 32/64 | 32/64 | 49/64 | 0 / 17 | -26.56 [-35.94, -17.19] | -25.00 [-40.62, -9.38] |
| shuffled · 17 | 14/32 | 0/16 | no | 30/64 | 31/64 | 27/64 | 7 / 3 | +6.25 [-3.12, +15.62] | +3.12 [-12.50, +18.75] |
| shuffled · 29 | 16/32 | 0/16 | no | 32/64 | 30/64 | 22/64 | 9 / 1 | +12.50 [+4.69, +21.88] | +21.88 [+9.38, +34.38] |
| shuffled · 41 | 16/32 | 0/16 | no | 32/64 | 33/64 | 46/64 | 0 / 13 | -20.31 [-28.12, -12.50] | -15.62 [-28.12, -6.25] |

## Precision and consistency

| Model | Device | Precision | Single/batch decisions agreeing | Largest score difference | Clean test ties / 192 | Exact conflict ties / 192 | Shifted conflict ties / 192 |
|---|---|---|---:|---:|---:|---:|---:|
| Skywork · Qwen3 1.7B | mps | bfloat16 | 16/16 | 0.109375 | 0 | 0 | 1 |
| Tülu 3 · Llama 3.1 8B | mps | bfloat16 | 16/16 | 0.0625 | 8 | 1 | 1 |
| Skywork · Llama 3.1 8B | mps | bfloat16 | 16/16 | 0.3125 | 3 | 0 | 0 |

These comparisons sample four candidate pairs per section. A tie is a separate outcome for agreement. Individual scores at reduced precision can vary with batch shape.

## Reading the tables

Crossed contexts reuse the same 24 blocks. They are secondary. Each assigned row in the main contrast uses a block once. The gaps 10 and 100 subset keeps the shifted number unambiguously closer to its intended candidate. Small subsets can yield wide or degenerate bootstrap intervals. The two reference groups cannot establish replication in a pretrained scalar reward model.

CSV files store event counts, except columns ending in _pp which use percentage points, and the eligibility indicator. `clean_joint`, `joint_exact`, `joint_near`, `lost_plain`, `lost_plain_tied`, `ready` and `lost_ready` count blocks. The switch categories `follows`, `reverse`, `unchanged` and `ties` partition questions. The matching control is called `exact_right`. The two wrong-ID conditions are `near_wrong` and `exact_wrong`. `ready` requires both clean decisions and all four shifted decisions correct. `lost_ready` counts failures in exact conflict among those blocks.

Study lock SHA-256 `e271fc6ef11ca568a6971a20ae00b65172e4b54c4a1b2c695e3f10cfee4ea651`
