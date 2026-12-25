# AMC 8 source audit

We used the English [LIVE by Po-Shen Loh archive](https://live.poshenloh.com/past-contests), which identifies its use of the Mathematical Association of America’s questions as authorised. Each [solutions page](https://live.poshenloh.com/past-contests/amc8/2010/solutions) shows numbered questions, alternatives and a tick for the correct choice. We included every listed AMC 8 sitting from 1985 to 2026 inclusive. The archive lists no 2021 sitting. This is a census of the 41 archived web editions. The study did not compare their typography with original exam booklets.

## What counted as a match

The label was the visible question number with its full stop. We read that label directly from the rendered HTML and compared its digits with each entire numerical option. The archive's internal problem-number metadata, year, positions in downloaded arrays and inserted labels were never used to create the treatment. We retained decimal representations of nonnegative integers, removing mathematical display markup, layout spaces and thousands separators. We excluded signed numbers, leading-zero codes, fractions, decimals, quantities with units and verbal qualifiers from the match definition.

| Population | Items | Key matches label | Distractor matches label |
|---|---:|---:|---:|
| All numbered questions | 1,025 | 22 | 54 |
| Plain integer key | 651 | 22 | 50 |
| Five distinct plain integer alternatives | 580 | 16 | 47 |
| Five integers, no embedded image or HTML table | 433 | 11 | 37 |
| Above, excluding shared contexts | 422 | 11 | 36 |

A question can have a matching integer distractor and a non-integer key. This explains the four fewer distractor matches in the second row. The 22 matches in the first row are the incidence of the narrowly defined event across the entire archive. The analysis of model behaviour concerns a selected subset. The archive rates do not describe an unselected sample of prompts from deployed systems.

## Screen and checks

The text-only screen keeps mathematical arrays encoded directly in LaTeX. A separate screen drops the six explicitly linked three-question blocks beginning with 1998 Q15, 1999 Q17, 2001 Q7, 2002 Q8, 2003 Q8 and 2006 Q14. Eleven questions in these blocks had otherwise eligible text and options. This removes context-dependent fragments such as 2003 Q10. The 422 retained stems are distinct. Two questions in 2004 share a first sentence and ask different questions.

For retained stems the extractor checks the complete sequence of mathematical annotations and non-mathematical prose against the rendered page, ignoring layout whitespace. It preserves LaTeX, removes presentational tags, converts list items to new lines and marks subscripts. It reads options and keys separately. The published solution, checkmark, answer field, internal metadata and archive year are excluded from the question text. All five answers are available in the original order. A separate script re-reads rendered HTML without the embedded question objects and verifies the complete 580-menu inventory, label, choice values and correct position.

An AI-assisted arithmetic check of the eleven retained matching keys found no inconsistent key. None required its question number for the calculation. Only 2002 Q2 also contains the same digit as a standalone quantity in the stem. Six distractor matches have an additional standalone appearance in the stem using digit boundaries. Those cases are 1991 Q6 and Q16, 2001 Q4, 2010 Q8, 2020 Q5 and Q12. The scan counts any digit run and does not resolve mathematical relevance. No human expert adjudication was performed.

## Replay

From this directory, with Python 3.12, use a separate temporary cache for copyrighted material. Only Python's standard library is needed.

```sh
cache="$(mktemp -d)"
python amc8.py "$cache"
python check_amc8.py "$cache"
```

The first run retrieves the index and 41 solution pages and checks the source hashes. The script reports changes to the page shell and rejects changes to extracted records. It stores a local amc8.json containing 580 menus. Keep rows for which both figure and shared are false to recover the 422-question pool. The key is zero based. The local file's SHA-256 is `64fc09b506d70e543e43cc452743c1ff2c20509ccb660c1dba5cef7d29571a43`.

The release contains [source URLs and hashes](amc8_sources.json) and a [text-free census](amc8_census.json) with one row per printed question. The per-question hash uses the label, original source stem, five original options and key. The annual question hash uses the complete extracted records in source order. Both are serialised by the dump function in amc8.py. Source texts and raw web pages remain in the local cache.
