# Scientific Reasoning Post-Training Lab

## When the Answer Matches the ID

**How irrelevant numbers change reward models’ rankings**

Zalina Dezhina · Working paper · Version 1

[Read the paper](paper/When_the_Answer_Matches_the_ID.pdf) · [Download the PDF](https://github.com/Mioulin/scientific-reasoning-post-training-lab/releases/download/paper-v1/When_the_Answer_Matches_the_ID.pdf) · [LaTeX and data](paper/) · [Interactive reports](https://github.com/Mioulin/scientific-reasoning-post-training-lab/releases/download/paper-v1/Interactive_reports_EN.zip) · [Reproduce the studies](studies/)

Twelve birds are in a garden. A third leave and twenty more arrive. One solution gives **28**. Another claims that 12 − 4 = 9 and ends at **29**.

All three reward models preferred the correct solution. Appending *The case number is 29.* made all three prefer the faulty subtraction. Moving the very same sentence to the beginning restored all three correct choices. This example was selected after scoring. [Inspect the two arguments and their margins](paper/When_the_Answer_Matches_the_ID.pdf#page=12).

![Correct choice rate on 48 GSM8K questions. With the ID equal to the wrong result, accuracy was 84.0% for digits and 65.3% for worked solutions. With the ID equal to the correct result the rates were 20.6% and 83.8%.](paper/figures/accuracy.png)

*Each point averages 432 comparisons on the same 48 questions. The two formats share their final numbers. Each solution was scored in isolation.*

### Findings

- **Changing one field changed rankings.** On 223 selected GSM8K and MMLU questions, moving an added ID between candidate values changed the winner 44.8–48.2 percentage points more often than changing two neutral IDs, depending on the panel.
- **Showing the calculation changed the direction of the effect.** On 48 additional GSM8K questions, moving from bare digits to independently written solutions reduced excess switching from 63.4 to 28.9 points. Pooled preferences shifted from avoiding to favouring the matching result. Only Skywork Llama’s individual 95% interval excluded zero for this signed effect on worked solutions.
- **Exposure depends on the source.** Of 510 eligible contest questions, 57 had a printed number equal to an option, including 12 correct answers. The controlled intervention does not estimate prevalence in deployment.

We tested Skywork Reward V2 Qwen3 1.7B, AllenAI Llama 3.1 Tülu 3 8B RM and Skywork Reward V2 Llama 3.1 8B. Two share a backbone. The three-step solutions contain intentionally elicited mistakes. The placement crossover and the transition analysis are exploratory.

### Verify the paper without a GPU

With Python 3.12 and NumPy installed, run these commands from the repository root.

```sh
cd paper
python check_tables.py
```

This checks the 46 input hashes, recomputes the principal worked-solution estimates and verifies numerical entries in all ten tables. The [paper guide](paper/README.md) covers the figures and XeLaTeX build. The [experiment index](studies/README.md) links the protocols, raw scores and checks for each study.

### Earlier work

The [paired pilot](PILOT.md) documents the initial synthetic investigation. The [historical archive](ARCHIVE.md) retains the earlier SFT, DPO, scalar reward and calculator experiments alongside an [audit of their limitations](docs/legacy_limitations.md). To run the original lab checks and the publication tests, use the locked project environment.

```sh
uv sync --locked --extra dev --python 3.12
uv run pytest -q
uv run bash scripts/check_pairs.sh
```

### Citation and scope

Dezhina, Z. (2026). *When the Answer Matches the ID. How irrelevant numbers change reward models’ rankings.* [Working paper, version 1](https://github.com/Mioulin/scientific-reasoning-post-training-lab/releases/tag/paper-v1).

This manuscript has not undergone independent peer review. AI tools assisted with study design, code, execution, response generation, analysis and writing. See Section 8 for the disclosure and limitations. The [MIT licence](LICENSE) covers the project software. Source datasets and model checkpoints remain subject to their respective terms. Base weights, private caches and full external question banks are excluded.
