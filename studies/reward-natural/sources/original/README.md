# Census of the original benchmark stems

**No visible irrelevant ID matched a screened correct answer in these 1,772 questions.** The underlying data cover the full [GSM8K test split](https://github.com/openai/grade-school-math) and all test rows in the eleven [MMLU subjects](https://huggingface.co/datasets/cais/mmlu) used in Experiment 5. This is a descriptive census of those files, including repeated questions. The analysis used no generated identifiers, metadata columns, synthetic answer choices or reward scores.

| Source | All rows | Positive integer key with optional suffix | Same digits in stem | Key matches an irrelevant ID |
|---|---:|---:|---:|---:|
| GSM8K | 1,319 | 1,317 | 83 (6.30%) | 0 |
| MMLU | 2,052 | 455 | 46 (10.11%) | 0 |
| Combined | 3,371 | 1,772 | 129 (7.28%) | 0 |

The denominator for both repeat and collision rates is the number of eligible keys. There were no exposed questions on which to measure a conditional change in model choice. There is no basis in this census for an estimate of zero behavioural sensitivity. These files cannot tell us how frequently case numbers appear in other document formats or production prompts.

## What was counted

* A key was the final GSM8K answer following the separator or the published correct MMLU option. The parser accepts a positive integer with optional thousands separators and an optional suffix from the explicit list in [census.py](census.py). This list includes units and named quantities. It excludes algebraic expressions, most compound answers, negative values, decimals and date-like strings. No key was repaired. Restriction to bare positive integer keys yields 118 lexical repeats and zero matching IDs in 1,644 cases.
* The search used the exact question field. A digit overlap means the key's numeral appeared as a digit run after removal of thousands separators. Decimal fragments are excluded. This liberal screen includes coefficients, fraction parts, exponents, chemical formulae and magnitudes of negative numbers. Each of the 129 hits was reviewed for its role in context. A test-score threshold at GSM8K row 386, for example, is incidental to the mean grade calculation. A threshold is a quantity even if the calculation does not require it.
* An irrelevant ID would identify the question or record independently of the task. A deliberately wider marker screen searched all 3,371 stems for numbering prefixes, references, hash marks and named labels. The vocabulary was refined after inspecting the source text. A review of all 58 flagged rows found no removable question or record numbers. One external question citation occurs in a statistics item with a non-numeric key. The review also identified structural labels, category numbers and names that refer to entities in the question. Sixteen questions had at least one such all-digit label, four of them with eligible keys. No eligible key or screened MMLU distractor matched a reviewed label. The alphanumeric class name in GSM8K row 696 is kept separately. MMLU distractor counts have no equivalent in GSM8K.
* The role annotations are AI-assisted, without independent expert adjudication. Marker coverage is vocabulary dependent. The separate inspection of all key overlaps catches potential matching IDs regardless of marker vocabulary, within the stated parsing rules. Spelled-out numbers and equivalent values in other formats remain outside scope.
* Deduplicating by SHA-256 of the exact question text leaves 3,327 distinct stems, 1,759 distinct eligible stems and 128 distinct overlap stems. All ID collisions remain zero. No confidence interval for unrelated populations follows from this fixed collection.

## Reproduction

Run from this directory with Python 3.12 and PyArrow 26.0.1. The first command verifies pre-existing source files or downloads missing public files. It checks [the original hashes](sources.json). The subsequent commands can run offline.

```sh
python fetch_original.py source
python census.py --source source --out replay
cmp rows.csv replay/rows.csv
cmp counts.csv replay/counts.csv
```

The [row index](rows.csv) gives zero-based source references, hashes and decisions for each question. An empty collision cell means the key is ineligible or no distractors exist. [Review decisions](decisions.csv) include a reason for every marker and overlap hit. The code checks that the hit sets and review keys correspond exactly. [Counts by subject](counts.csv) include bare-key and duplicate checks.
