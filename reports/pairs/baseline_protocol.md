# Exploratory controls after the primary analysis

Two questions arose after inspecting the paired estimates. Could low scores simply reflect underfitting? Does the original Qwen instruction model already rank these alternatives well?

1. For all nine final reward models, report preference accuracy on their **own** 384 training comparisons, separately for the 288 arithmetic comparisons and 96 lookup comparisons. Compare to the corresponding randomly initialized scorer before updates, checking parameter fingerprints. These are in-sample figures on different menus. Also check random initial ranks on the shared test menu.
2. Use the unchanged Qwen2.5-0.5B-Instruct language model. Rank each compact test candidate by the sum of the three digit log probabilities given the exact system message, question, assistant prefix, JSON opening and any earlier answer digits. The numerator is the probability of an equal-length digit continuation, excluding the common JSON suffix. Check token boundaries and teacher forcing on single examples. Report point and joint results for every test family. Reuse the same rule on the 32 new record-ID blocks.

These are post hoc diagnostics. No hyperparameter selection or training. The likelihood baseline has a different scoring rule. Comparing it with a new reward head cannot tell us which capability was changed inside the network.
