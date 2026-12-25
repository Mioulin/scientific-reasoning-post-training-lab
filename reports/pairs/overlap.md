# Numerical overlap audit

None of the **1,216** new numerical conditions matched an earlier task in the same family. The [608 pairs](../../experiments/pairs/items.jsonl) have SHA-256 `e455028f96db8389271912149904e8722c998ddf3447bbc0b3768fd824f14ed9`.

The audit extracted decimal digit runs with `[0-9]+`, converted them to integers and sorted them, retaining multiplicities. The key combines the task family and that tuple. This flags even reversed operands. Both wordings of a question give the same key.

All eight split files matched the published [synthetic-v2](../../experiments/dataset_manifest.json) and [program-v1](../../experiments/toolstudy/data_manifest.json) hashes. The comparison included 576 and 736 prompts respectively, plus 144 from the exploratory 72-pair pilot and two from its separate illustration. After deduplication, the reference set contained 1,437 keys. Only three families occurred in both the reference set and the new study.

| Family | Earlier unique keys | New keys | Shared keys |
|---|---:|---:|---:|
| Rate | 209 | 240 | 0 |
| Difference | 208 | 240 | 0 |
| Mean | 160 | 240 | 0 |

Every earlier prompt in these three families used numbers at most 199. Every new prompt contains a number of at least 200. Ignoring the family produced 20 matches, all between a sample size in an earlier causality question and a value in a new copy task. Individual numbers can therefore recur.

Run `python -m scireason.pairs_verify` from the repository root in the installed environment to check the new prompts, exact answers, operand bounds and separation of all four candidate values across blocks. The historical comparison above additionally used the earlier split files and pilot prompts. This audit cannot determine what appeared in model pretraining.
