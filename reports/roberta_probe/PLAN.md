# Frozen RoBERTa probe protocol

This is an additional architecture check, specified after designing the synthetic tasks. Before scoring the test split, freeze this protocol, the configuration, input file and analysis code by SHA-256. A loading check may use train prompts. No dev selection, hyperparameter search, early stopping, repeated seeds or test-driven exclusions are planned.

Use the existing RoBERTa-base snapshot offline in float32 on CPU with three intra-op threads and one inter-op thread. Keep the encoder frozen in evaluation mode. Feed the tokenizer the question and the compact JSON response as a text pair. Use the final hidden vector at the first token, with no pooler or language-model head.

Each of the 192 training items has two questions with correct answers x and y, where x < y < z and z is the foil. Each condition fits one scalar linear head with no intercept on all 384 preferences. One-sided training uses wrong answers y and z. Mirrored training uses wrong answers y and x. Use only standard wording in training.

For each condition independently compute d = h(correct) − h(wrong), then s = sqrt(mean ||d||²) on training data. Fit w by minimizing mean((d·w/s − 1)²) + 0.01 ||w||². Solve the normal equations once. Score each candidate independently by h·w/s.

For each head score all six test families, 64 blocks per family. The main test offers x and y for both questions, using the original phrasing and separately the supplied paraphrases. A control with standard wording offers [x, y] then [y, z]. Reuse the same scores for shared inputs.

Report strict point accuracy and counts per family for both correct, both wrong, unchanged selected value, mixed outcomes and ties. An exact tie earns zero point credit and puts the pair in the tie category. For a shared candidate set, mixed pairs always choose the same value. For the control, an unchanged value can only be y. Track equal rank separately. Pooled counts are descriptive. The same 64 blocks share candidate values across families, and paraphrases reuse the same problems.
