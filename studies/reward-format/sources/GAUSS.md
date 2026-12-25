# Waterloo Gauss Grade 7 source check

The ten University of Waterloo contest papers from 2015 to 2024 each contain 25 questions. The publisher's ordered lists display decimal markers in three sections starting at 1, 11 and 21. The text conversion preserves these visible markers, renders the five option labels as (A) to (E), retains inline mathematical notation and normalises whitespace. A second parser checked the 20 contest and solution file hashes, list numbering, option order, published keys and both prompt hashes for all 88 eligible questions.

Of 250 questions, 127 contained a nested menu of five distinct non-negative integers written with contiguous digits. We excluded 39 with additional list, image, table, superscript or subscript markup. This conservative rule also excludes some readable items. Two further menus in [2018](https://cemc.uwaterloo.ca/sites/default/files/documents/2018/2018Gauss7Contest.html) sit outside their question elements. Both have diagrams and neither has a matching option.

Ten question numbers matched an option. The only correct match, [2021 Q6](https://cemc.uwaterloo.ca/sites/default/files/documents/2026/2021Gauss7Contest.html), also contains 6 as a probability denominator. In [2024 Q5](https://cemc.uwaterloo.ca/sites/default/files/documents/2024/2024Gauss7Contest.html), 5 is also a side length. All eight matches absent from the stem are distractors. This sample alone provides little information about rejecting a correct answer.

As a descriptive sensitivity check, allowing TeX thin spaces inside integers adds 2017 Q25, 2020 Q3 and 2021 Q1. Only the last adds a match, with a distractor already present in the stem. That gives 11 matches in 91 questions, compared with 10 in 88 under the scoring rule.
