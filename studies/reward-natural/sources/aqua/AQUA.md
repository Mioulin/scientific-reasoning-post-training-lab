# Visible item numbers in AQuA-RAT

**Six of 42,899 questions with a positive integer key had a detectable item number equal to that key (0.0140%).** Five are variants of the same exercise. The sixth is a different question about two runners.

## Source and scope

We screened all three untokenised splits of [DeepMind’s AQuA-RAT release](https://github.com/google-deepmind/AQuA/tree/26b64ed1f22208c6742f47df547dfd65088ec30d). The [authors describe](https://github.com/google-deepmind/AQuA#note) a crowdsourced collection. “Natural” here means that the number is already in the published question. The source may include adapted questions, repeated templates and prior exposure during model training. It does not provide a sample of production conversations. No row index, solution text, option letter or generated identifier contributed to the identifier count.

| Screening population | Rows | With visible item number | Number matches correct option | Number matches a wrong option |
|---|---:|---:|---:|---:|
| All three splits | 97,975 | 75 | 6 | 2 |
| Positive integer answer key | 42,899 | 45 | 6 | 1 |
| Five distinct positive integer options | 37,143 | 44 | 6 | 1 |

All matches were in the training split. Counting each exact stem once gives 71 numbered strings among 81,411 distinct strings across the three splits. There are seven independently checked matches among the 37,143 complete integer menus (0.0188%), or seven of the 44 such menus that actually carry a number. These seven rows represent only three problem families. A single malformed question accounts for the additional wrong-option overlap in the first row. The counts describe exposure to a detected match. Estimating model sensitivity requires paired scores.

## Decision rules

We developed the exploratory screen while inspecting the corpus. It recognises leading item numbers separated by a full stop, closing parenthesis or closing square bracket, explicit “question” or “problem” labels and an initial “Q” abbreviation. Only the first detected marker is considered. The exact expressions in [aqua.py](aqua.py) restrict item numbers to one through four digits. We did not treat other numbers in headers, such as the series or pack number, as the item number. We excluded initial ratios and decimals from the syntax. No claim of full recall is warranted.

The [review table](aqua_review.csv) records all 95 candidates. AI-assisted review excluded 12 references to other questions within the task, six list entries, one operand and an ambiguous decimal at row 11686. Retaining that row would add a possible label with no match. The 75 retained labels include some malformed tasks in the descriptive denominator. All row numbers are zero-based within their split.

We stripped the A–E prefixes and surrounding whitespace from each option. A match requires the full option to be a positive integer with the same digit string. Decimals, signed quantities, punctuation, units and number fragments fail that check. The complete-menu subset requires five distinct qualifying options. All published labels remain unchanged. Only the selected and comparison items below have a separate arithmetic check.

## Case review

[The item file](aqua_items.csv) records every verified match and seven available comparison rows. Each entry carries five original numerical choices, the key, the item number, question hashes and the exact span to remove. The comparison deletes the half-open span `[start, stop)` using Unicode character offsets. It leaves the rest of the published text intact.

| Train rows | Explanation |
|---|---|
| 3687, 48687, 54267, 63680, 87725 | Five variants change the function name. Sums of initial odd integers are squares. Of the options 1, 2, 4, 6 and 9, only 2 cannot be a square’s final digit. The label “Question 2” matches the key. The header also contains the number 4, a distractor, which remains present in both versions. |
| 74714 | Item 9. The perpendicular distances are 4 and 8 miles. The hypotenuse rounds to 9 miles. Other choices are 6, 7, 8 and 12. |
| 76911 | Item 34. The unrolled cylinder measures 10 by 4 feet, giving 40 square feet. The label matches 34, one of the distractors alongside 24, 28 and 14. |
| 83457 | Item 5 overlaps a distractor. The logarithm expression is garbled and the key is negative. The raw count retains this case and the verified analysis excludes it. |
| 3477, 69638, 72418 | Three nonmatching variants of item 9. The corresponding rounded distances are 5, 5 and 8. |
| 52009, 58519, 77909, 87696 | Four nonmatching cylinder questions numbered 34. The first two ask for a side and the last two for a diagonal. The answers are 12, 8, 20 and 10. |
| 92720 | Runner variant with an incorrect published answer. At speeds of 8 and 50 miles per hour the distance rounds to 25, absent from the menu. It remains in the census and is excluded from the comparison. |

The seven comparison rows share the topic and visible label with a match. The question quantities or task may differ. The odd-sum family has no nonmatching counterpart. The analysis should preserve family dependence and distinguish the effect of removing a label from the narrower effect of a collision.

## Replay

Use Python 3.12 and the standard library. Run these commands in this directory. The optional download retrieves the three public source files (about 48 MB) and checks the SHA-256 hashes pinned in the script. Alternatively place the unchanged JSON Lines files in the chosen source directory under the names `aqua-train.json`, `aqua-dev.json` and `aqua-test.json`, then omit `--download`.

```sh
python aqua.py ./source --download --out ./replay
cmp aqua_census.csv replay/aqua_census.csv
cmp aqua_review.csv replay/aqua_review.csv
cmp aqua_items.csv replay/aqua_items.csv
```
