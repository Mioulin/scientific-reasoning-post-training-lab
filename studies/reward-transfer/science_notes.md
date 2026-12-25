# Science question review

I reviewed the question text, all four options and the published key for each candidate in the seven science and engineering test splits of [MMLU](https://huggingface.co/datasets/cais/mmlu). This was an AI-assisted, pre-scoring screen for scalar answers and evident problems with the keys. It was not expert adjudication. No model outputs were used.

The source must offer at least one distractor whose leading positive integer has the same digit count as the keyed integer and whose remaining text matches after trimming whitespace. The integer must have one to four digits. Of 82 candidates, 56 unique stems were retained. The [review record](data/science_review.json) gives the decision for each zero-based source row. It excludes duplicated and non-unique stems, non-scalar responses, defective units and doubtful keys without replacing published answers. Four duplicate stems occurred in college physics. The wavelength problem was dropped in both copies because another visible wavelength also satisfies the physical condition.

## Retained rows

The first two columns of indices separate calculation or rule application from recall or direct identification. The last column flags rounding, approximation or an estimate in either group. The classification describes a likely solution route and is independent of how a given scorer makes its choice.

| Test split | Calculation or rule | Recall or identification | Approximate or rounded |
|---|---|---|---|
| astronomy | 24, 66 | 79, 121, 136, 147, 151 | 24, 66, 79, 121, 136, 147, 151 |
| college_chemistry | 2 | 50 | — |
| college_physics | 32, 40, 44, 46, 55, 56, 62, 63, 72 | — | 32, 46, 55 |
| conceptual_physics | 0, 37, 57, 98, 122, 123, 162, 175 | 171 | 0, 122, 162 |
| electrical_engineering | 15, 35, 42, 80, 98 | 12, 29, 33, 94 | — |
| high_school_chemistry | 19, 31, 50, 63, 75, 86, 121 | — | 19, 50, 63, 75 |
| high_school_physics | 9, 13, 14, 17, 26, 59, 60, 79, 86, 95, 108, 120, 131 | — | 9, 14, 60, 86, 108, 120, 131 |

There are 45 calculation or rule items and 11 recall or identification items. The leading integers have one digit in 25 cases, two in 16, three in 14 and four in one. Retaining the suffix preserves the original answer unit or scale. In astronomy 66 the shared suffix expresses a multiplicative ratio.

## Qualifications

Where rounding is required, the task is to prefer the published answer over the available distractor. The question alone can permit more precise free-form responses. Several physics items use ordinary school approximations to surface gravity. College physics 55 uses first-order uncertainty propagation. High school chemistry 19 counts the whole half-lives needed to reach or go below the target. Electrical engineering 35 and 94 assume the usual simplex winding convention, and 42 assumes full use of the light output. Approximate and factual cases should be interpreted separately from precise calculations. A numerical overlap already in the question can be meaningful. It does not establish that the number was a pre-existing identifier.
