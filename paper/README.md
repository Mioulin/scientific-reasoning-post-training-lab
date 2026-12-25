# When the Answer Matches the ID

Zalina Dezhina · Scientific Reasoning Post-Training Lab · Working paper

This package contains the English manuscript, bibliography, three vector figures, archived study extracts and the paper's additional analyses. Version 1 is a working paper. It has not undergone independent peer review. AI tools assisted with design, coding, response generation, evaluation, analysis and writing. Section 8 describes the limits of the evidence.

[Read the PDF](https://github.com/Mioulin/scientific-reasoning-post-training-lab/releases/download/paper-v1/When_the_Answer_Matches_the_ID.pdf) · [Versioned release](https://github.com/Mioulin/scientific-reasoning-post-training-lab/releases/tag/paper-v1)

## Build the manuscript

For Overleaf, import the ZIP as a project, choose main.tex as the main document and XeLaTeX as the compiler. All three PDF figures are included. Python and model weights are unnecessary for typesetting. For a local TeX installation, run these commands at the project root.

~~~sh
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
~~~

The verified build used Tectonic 0.17.0, a XeTeX-based engine with integrated BibTeX. Run `tectonic main.tex` with the required packages available. The layout uses A4 paper, the standard article class and NewTX. Different TeX distributions can produce different page breaks.

## Check the paper data

Run these commands at the project root in a Python environment with NumPy. Matplotlib is needed only for regenerating the figures. Keep Python assertions enabled.

~~~sh
python check_tables.py
python figures.py
~~~

* **analysis.py** verifies input hashes and reconstructs the main 48-question results from the two score columns of each comparison, including signs, ties, pairing, primary intervals and both placement orders. It writes derived.json. The same 48 questions and nine decisions per question underlie these calculations.
* **check_tables.py** runs that analysis and tests the manuscript's numerical entries against source extracts for all ten tables. It does not parse the typeset PDF or rerun the reward models.
* **derived.json** stores exploratory results added for the paper. The two matrices compare digits to solutions and leading to trailing fields. Rows give the first condition, columns the second. Both axes use the order avoid, always valid, always flawed, follow. Under neutral swaps the names denote the same signed transition patterns without actual matches. Interval arrays give estimate, lower and upper 95% bounds in fractions. The checkpoint order is Qwen3, Tülu 3 and Skywork Llama. The difference adjusted for neutral movement subtracts the change for control A from the key condition and control B from the foil condition.
* **figures.py** uses saved rates, effect intervals and crossover estimates. It overwrites the vector files in figures. Regenerated graphics may differ slightly with library versions.

## Trace the evidence

The manifest lists every copied input, its original study-relative path and its SHA-256 digest. The letter E in a filename denotes an experiment. E12 denotes the combined Experiments 1 and 2. The original protocols and generation instructions are archived research materials. They document the methods used in the studies.

| Paper content | Main inputs |
|---|---|
| Tables 1 and 8 | E12 test contrasts and matched counts |
| Table 2 | E5 primary and pooled estimates |
| Tables 3–5 and 9–10 | E8 candidate scores, rates, effects, stage contrasts, four-way results and position cases |
| Table 6 | E7 primary and summary, E6 joint counts and precision replay |
| Table 7 | E4 summary and contrasts |
| Training and transfer | E3 group means and paired effects, E4 margins and gates, E5 summary |
| Figures 1–3 | E8 rates, effects and position effects |

The 48 GSM8K tasks in E8 exclude the 64 scored in E5. The contest subset reuses the same 12 key matches and 12 controls from E6 and E7. Do not add these item counts across studies. E5 net avoidance does not subtract neutral swaps. E8 excess avoidance does. Study-specific uncertainty and multiplicity rules are in the paper and archived plans.

The 288 E8 response texts are stored in data/e8_inputs.json under candidates. Within each question the order is valid, early, middle and late. The data/e8_panel.json entries give matching source IDs, keys and role assignments. The study plans reflect decisions before inference. The manuscript identifies additional analyses. The artificial ID tests do not measure prevalence in deployment.

## Scope of the snapshot

The package supports verification of the reported comparisons from saved scores and summary tables. It excludes raw benchmark question files, base checkpoints, caches and full training artefacts. A complete inference or training rerun needs the original study repositories and their source data. The study protocols were fixed locally. No external registration is claimed.

To refresh the paper extracts from a separate copy of the original study directories, run `python collect.py ../studies` in a working copy. The expected directory names are recorded in manifest.json. This optional command overwrites the paper data and manifest. It is unnecessary for the checks above.
